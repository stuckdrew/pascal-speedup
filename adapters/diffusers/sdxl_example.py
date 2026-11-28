"""Pascal's Layer + diffusers (Apache-2.0): SDXL txt2img / img2img / Enhance with the UNet's heavy math on int8 DP4A.
Standalone (no ComfyUI). Sized for a 4 GB Pascal card (GTX 1050 Ti) on a 16 GB box.

    python sdxl_example.py --prompt "a red bicycle against a brick wall" --out bike.png
    python sdxl_example.py --prompt-file prompts.txt --out outdir --enhance   # several prompts, one process, + Enhance
    python sdxl_example.py --init-image in.png --strength 0.5 --prompt "..."  # img2img
    python sdxl_example.py --lora none --steps 20 --cfg 7                     # plain SDXL Base, no Lightning

Models (not redistributed): a single-file SDXL checkpoint (default: stock SDXL Base 1.0, CreativeML OpenRAIL++-M)
and optionally a LoRA with lora_unet_<diffusers name> keys (default: ByteDance SDXL-Lightning 4-step). Decode: TAESDXL
(madebyollin/taesdxl, MIT; auto-downloaded from a pinned revision, sha256-checked against taesdxl.sha256) by default;
--vae full = the checkpoint's own VAE, tiled, fp32.

How it fits in 4 GB VRAM / 16 GB RAM (patterns ported from wan_example.py):
  1. One-time prep (cache miss): the checkpoint is read with from_single_file (fp16, CPU), the LoRA is fused by hand
     (W += up @ down * alpha / rank * scale, fp32 math), the text encoders + VAE + UNet config are saved in diffusers
     format, the UNet's non-stored tensors ("rest", fp16) and the int8 store go to ~/.cache/pascals-layer/stores,
     keyed by checkpoint + LoRA identity (name, size, mtime) + LoRA scale + skip + convs. The pipeline is dropped.
  2. Lean load (every run): meta UNet skeleton + the rest file; the int8 store loads from the cache, so the fp16/fp32
     weights of the stored Linears never exist in RAM. Non-stored convs/Linears keep fp16 storage on the GPU and
     compute in fp32 (Pascal fp16 math is slow); norms fp32.
  3. Prompt embeddings: CLIP-L + bigG on the CPU only for prompts not yet cached (key: checkpoint + prompt + negative).
  4. Decode: h.release_vram() drops the store's resident layers first, then TAESDXL (or the tiled full VAE).
"""
import argparse, gc, hashlib, json, os, resource, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on 4 GB
import torch

import pascals_layer

CACHE = os.path.expanduser(os.environ.get("PASCALS_LAYER_CACHE", "~/.cache/pascals-layer"))
CKPT = os.environ.get("PL_SDXL_CKPT", "models/sd_xl_base_1.0.safetensors")              # or --ckpt
LORA = os.environ.get("PL_SDXL_LORA", "models/sdxl_lightning_4step_lora.safetensors")   # or --lora
TAESDXL_REPO, TAESDXL_REV = "madebyollin/taesdxl", "b20258aaef75ef61e659c1e0f14f251cf0ad153e"
TAESDXL_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
TAESDXL_SHA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taesdxl.sha256")
TIMES = {}


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ident(path):
    return (os.path.basename(path), os.path.getsize(path), int(os.path.getmtime(path))) if path else None


def cache_key(ckpt, lora, lora_scale, skip, convs):
    return hashlib.sha1(repr((_ident(ckpt), _ident(lora), float(lora_scale) if lora else 0.0, sorted(skip),
                              bool(convs))).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------- LoRA
def fuse_lora(unet, path, scale=1.0):
    """Fuse a LoRA whose keys are lora_unet_<diffusers module name with '_'>.{lora_down,lora_up}.weight[, .alpha]
    (SDXL-Lightning style) into the UNet's Linear/Conv2d weights in place. -> number of layers fused."""
    from safetensors import safe_open
    f = safe_open(path, framework="pt", device="cpu")
    keys = set(f.keys())
    bases = {k.rsplit(".lora_down.weight", 1)[0] for k in keys if k.endswith(".lora_down.weight")}
    n = 0
    for name, m in unet.named_modules():
        if not isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            continue
        b = "lora_unet_" + name.replace(".", "_")
        if b not in bases:
            continue
        down = f.get_tensor(b + ".lora_down.weight").float()
        up = f.get_tensor(b + ".lora_up.weight").float()
        r = down.shape[0]
        alpha = f.get_tensor(b + ".alpha").item() if b + ".alpha" in keys else r
        d = (up.flatten(1) @ down.flatten(1)).reshape(m.weight.shape) * (alpha / r * scale)
        m.weight.data = (m.weight.data.float() + d).to(m.weight.dtype)
        bases.discard(b)
        n += 1
    if bases:
        raise RuntimeError("LoRA keys with no matching UNet module: %s" % sorted(bases)[:5])
    return n


# ---------------------------------------------------------------------------------------------------------- prep
def paths(a):
    key = cache_key(a.ckpt, a.lora, a.lora_scale, a.skip_list, a.convs)
    sd = os.path.join(CACHE, "stores")
    comp = os.path.join(CACHE, "sdxl-components", hashlib.sha1(repr(_ident(a.ckpt)).encode()).hexdigest()[:16])
    return {"store": os.path.join(sd, "sdxl-%s.pt" % key), "rest": os.path.join(sd, "sdxl-%s.rest.safetensors" % key),
            "comp": comp, "embeds": os.path.join(CACHE, "sdxl-embeds")}


def prep(a, P):
    """One-time: checkpoint -> (text encoders, VAE, UNet/scheduler config) in diffusers format + int8 store + rest."""
    from diffusers import StableDiffusionXLPipeline
    from safetensors.torch import save_file
    t0 = time.perf_counter()
    pipe = StableDiffusionXLPipeline.from_single_file(a.ckpt, torch_dtype=torch.float16)
    TIMES["prep_read_ckpt_s"] = round(time.perf_counter() - t0, 1)
    if not os.path.exists(os.path.join(P["comp"], "unet", "config.json")):
        for n in ("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "vae"):
            getattr(pipe, n).save_pretrained(os.path.join(P["comp"], n))
        pipe.scheduler.save_config(os.path.join(P["comp"], "scheduler"))
        pipe.unet.save_config(os.path.join(P["comp"], "unet"))
    unet = pipe.unet
    del pipe
    _free()
    if a.lora:
        t1 = time.perf_counter()
        n = fuse_lora(unet, a.lora, a.lora_scale)
        print("LoRA fused into %d layers in %.0f s" % (n, time.perf_counter() - t1))
    stored = {nm for nm, _ in pascals_layer.store.eligible_linears(unet, pascals_layer.engine.split_patterns(a.skip_list))}
    rest = {k: v.contiguous() for k, v in unet.state_dict().items() if k.rsplit(".", 1)[0] not in stored}
    os.makedirs(os.path.dirname(P["rest"]), exist_ok=True)
    save_file(rest, P["rest"] + ".tmp")
    os.replace(P["rest"] + ".tmp", P["rest"])
    t1 = time.perf_counter()
    h = pascals_layer.patch(unet, skip=a.skip_list, device=a.device, convs=a.convs, keep_originals=False,
                            store_cache=P["store"], attention=False, collapse_padding=not getattr(a, "no_collapse_padding", False))
    TIMES["prep_store_build_s"] = round(time.perf_counter() - t1, 1)
    h.release()
    del unet, rest, h
    _free()
    TIMES["prep_total_s"] = round(time.perf_counter() - t0, 1)
    print("prep done in %.0f s" % TIMES["prep_total_s"])


def _fp16_storage_fp32_compute(unet, stored):
    """Non-stored Linear/Conv2d: fp16 weights on the GPU, fp32 math (Pascal fp16 is ~1/64 rate). Other params fp32."""
    F = torch.nn.functional
    n = 0
    for name, m in unet.named_modules():
        if name in stored:
            continue
        if isinstance(m, torch.nn.Linear):
            m.forward = (lambda mm: lambda x: F.linear(x.float(), mm.weight.float(), None if mm.bias is None else mm.bias.float()))(m)
            n += 1
        elif isinstance(m, torch.nn.Conv2d):
            m.forward = (lambda mm: lambda x: mm._conv_forward(x.float(), mm.weight.float(),
                                                               None if mm.bias is None else mm.bias.float()))(m)
            n += 1
        else:
            for k, p in list(m.named_parameters(recurse=False)):
                if p.is_floating_point() and p.dtype != torch.float32:
                    setattr(m, k, torch.nn.Parameter(p.data.float(), requires_grad=False))
    return n


def _chunk_ff(unet, tokens=4096):
    """Feed-forward (GEGLU, 4x... 8x wide) in token chunks: at Enhance size (1248x1824) one level-1 GEGLU output is
    ~360 MB fp32; chunking caps it. No-op at 832x1216 (3952 tokens at level 1)."""
    from diffusers.models.attention import FeedForward
    for m in unet.modules():
        if isinstance(m, FeedForward):
            f = m.forward
            m.forward = (lambda f: lambda x, *a, **k: f(x, *a, **k) if x.dim() != 3 or x.shape[1] <= tokens else
                         torch.cat([f(c, *a, **k) for c in x.split(tokens, dim=1)], 1))(f)


def load_unet(a, P):
    """Lean load: meta skeleton + rest file + cached int8 store (prep() first if the cache is missing)."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from diffusers import UNet2DConditionModel
    from safetensors import safe_open
    if not (os.path.exists(P["store"]) and os.path.exists(P["rest"]) and os.path.exists(os.path.join(P["comp"], "unet"))):
        prep(a, P)
    t0 = time.perf_counter()
    with init_empty_weights():
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(os.path.join(P["comp"], "unet"))).eval()
    stored = {n for n, _ in pascals_layer.store.eligible_linears(unet, pascals_layer.engine.split_patterns(a.skip_list))}
    with safe_open(P["rest"], framework="pt", device="cpu") as fh:
        for k in fh.keys():
            t = fh.get_tensor(k)     # keep the file's dtype (fp16); the meta skeleton defaults to fp32
            set_module_tensor_to_device(unet, k, "cpu", value=t, dtype=t.dtype)
    TIMES["rest_load_s"] = round(time.perf_counter() - t0, 1)
    ts = time.perf_counter()
    h = pascals_layer.patch(unet, skip=a.skip_list, device=a.device, convs=a.convs, keep_originals=False,
                            store_cache=P["store"], attention=not a.no_int8_attn,
                            collapse_padding=not getattr(a, "no_collapse_padding", False))
    TIMES["store_load_s"] = round(time.perf_counter() - ts, 1)
    left = [n for n, p in list(unet.named_parameters()) + list(unet.named_buffers()) if p.is_meta]
    if left:
        raise RuntimeError("weights missing after lean load: %s" % left[:5])
    n = _fp16_storage_fp32_compute(unet, stored)
    _chunk_ff(unet)
    unet.to(a.device)
    _free()
    TIMES["unet_ready_s"] = round(time.perf_counter() - t0, 1)
    TIMES["unet_gpu_mb"] = round(torch.cuda.memory_allocated() / 2**20)
    print("UNet ready in %.1f s: %d Linears on the int8 store, %d fp16-storage layers, %d MB on the GPU" % (
        TIMES["unet_ready_s"], len(stored), n, TIMES["unet_gpu_mb"]))
    return unet, h


# ---------------------------------------------------------------------------------------------------------- text
def encode_prompts(a, P, prompts):
    """-> {prompt: (pe, neg_pe, pooled, neg_pooled)} fp32 CPU tensors; CLIP-L + bigG on the CPU, cached on disk."""
    os.makedirs(P["embeds"], exist_ok=True)
    out, todo = {}, []
    for p in prompts:
        f = os.path.join(P["embeds"], hashlib.sha1(repr((_ident(a.ckpt), p, a.negative)).encode()).hexdigest()[:16] + ".pt")
        if os.path.exists(f):
            out[p] = torch.load(f)
        else:
            todo.append((p, f))
    if not todo:
        return out
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from diffusers import StableDiffusionXLPipeline
    t0 = time.perf_counter()
    c = P["comp"]
    pipe = StableDiffusionXLPipeline(
        vae=None, unet=None, scheduler=None,
        text_encoder=CLIPTextModel.from_pretrained(os.path.join(c, "text_encoder"), torch_dtype=torch.float32),
        text_encoder_2=CLIPTextModelWithProjection.from_pretrained(os.path.join(c, "text_encoder_2"), torch_dtype=torch.float32),
        tokenizer=CLIPTokenizer.from_pretrained(os.path.join(c, "tokenizer")),
        tokenizer_2=CLIPTokenizer.from_pretrained(os.path.join(c, "tokenizer_2")))
    with torch.inference_mode():
        for p, f in todo:
            r = pipe.encode_prompt(p, device=torch.device("cpu"), do_classifier_free_guidance=True,
                                   negative_prompt=a.negative or None)
            out[p] = tuple(t.float().contiguous() for t in r)
            torch.save(out[p], f)
    TIMES["text_encode_s"] = round(time.perf_counter() - t0, 1)
    print("encoded %d prompt(s) on the CPU in %.0f s" % (len(todo), TIMES["text_encode_s"]))
    del pipe
    _free()
    return out


# ---------------------------------------------------------------------------------------------------------- VAE
def _taesdxl_dir():
    """TAESDXL (MIT) at a pinned revision, sha256-checked against taesdxl.sha256 next to this file."""
    d = os.path.join(CACHE, "taesdxl", TAESDXL_REV[:12])
    want = {}
    if os.path.exists(TAESDXL_SHA_FILE):
        for ln in open(TAESDXL_SHA_FILE):
            if ln.strip():
                s, n = ln.split()
                want[n] = s
    for n in TAESDXL_FILES:
        p = os.path.join(d, n)
        if not os.path.exists(p):
            import urllib.request
            os.makedirs(d, exist_ok=True)
            urllib.request.urlretrieve("https://huggingface.co/%s/resolve/%s/%s" % (TAESDXL_REPO, TAESDXL_REV, n), p + ".part")
            os.replace(p + ".part", p)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if n in want and want[n] != got and not os.environ.get("PL_NO_SHA"):
            raise SystemExit("%s sha256 mismatch (custom weights: set PL_NO_SHA=1)" % p)
        want.setdefault(n, got)
    if not os.path.exists(TAESDXL_SHA_FILE):
        with open(TAESDXL_SHA_FILE, "w") as fo:
            fo.writelines("%s %s\n" % (s, n) for n, s in sorted(want.items()))
    return d


class Vae:
    """Encode/decode with TAESDXL ('tiny') or the checkpoint's VAE ('full', fp32, tiled). Latents in UNet scale."""

    def __init__(self, kind, P, device):
        from diffusers import AutoencoderKL, AutoencoderTiny
        self.kind, self.device = kind, device
        if kind == "tiny":
            self.m = AutoencoderTiny.from_pretrained(_taesdxl_dir(), torch_dtype=torch.float32).eval()
        else:
            self.m = AutoencoderKL.from_pretrained(os.path.join(P["comp"], "vae"), torch_dtype=torch.float32).eval()
            # 512 px tiles (default 1024 OOMs next to the 1.4 GB fp16 UNet rest on a 4 GB card), 25% overlap blend
            self.m.enable_tiling()
            self.m.tile_sample_min_size, self.m.tile_latent_min_size = 512, 64
        self.sf = self.m.config.scaling_factor
        self.tile_px = 832 * 1216

    def _tiles(self, px):
        # tile above the txt2img size: TAESDXL's full-res 64-ch fp32 activations are ~0.6 GB each at 1248x1824
        if px > self.tile_px:
            self.m.enable_tiling()
        else:
            self.m.disable_tiling()

    @torch.inference_mode()
    def decode(self, lat):
        if self.kind == "tiny":
            self._tiles(lat.shape[-1] * lat.shape[-2] * 64)
        self.m.to(self.device)
        x = self.m.decode(lat.to(self.device, torch.float32) / self.sf).sample
        self.m.to("cpu")
        return x

    @torch.inference_mode()
    def encode(self, img):
        if self.kind == "tiny":
            self._tiles(img.shape[-1] * img.shape[-2])
        self.m.to(self.device)
        r = self.m.encode(img.to(self.device, torch.float32))
        lat = r.latents if hasattr(r, "latents") else r.latent_dist.mean
        self.m.to("cpu")
        return lat * self.sf


def to_pil(x):
    from PIL import Image
    x = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


def from_pil(img):
    import numpy as np
    return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).float().permute(2, 0, 1)[None] / 127.5 - 1


# ---------------------------------------------------------------------------------------------------------- sampling
def make_scheduler(a, P):
    from diffusers import EulerDiscreteScheduler, DPMSolverMultistepScheduler
    cfg = EulerDiscreteScheduler.load_config(os.path.join(P["comp"], "scheduler"))
    if a.sampler == "dpmpp":
        return DPMSolverMultistepScheduler.from_config(cfg, use_karras_sigmas=True)
    # SDXL-Lightning: Euler, trailing timesteps (ComfyUI: euler + sgm_uniform)
    return EulerDiscreteScheduler.from_config(cfg, timestep_spacing="trailing")


class Runner:
    def __init__(self, a, P, unet, h):
        from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline, AutoencoderTiny
        self.a, self.h, self.unet = a, h, unet
        self.vae = Vae(a.vae, P, a.device)
        # config-only VAE stub for the pipelines (scale factor 8, scaling 1.0): we hand them UNet-scale latents and
        # take latents back, the real encode/decode is self.vae
        stub = AutoencoderTiny(encoder_block_out_channels=(1,), decoder_block_out_channels=(1,),
                               num_encoder_blocks=(1,), num_decoder_blocks=(1,))
        stub.register_to_config(scaling_factor=1.0, block_out_channels=(1, 1, 1, 1))
        comp = dict(vae=stub, unet=unet, scheduler=make_scheduler(a, P), text_encoder=None, text_encoder_2=None,
                    tokenizer=None, tokenizer_2=None)
        self.t2i = StableDiffusionXLPipeline(**comp)
        self.i2i = StableDiffusionXLImg2ImgPipeline(**comp, requires_aesthetics_score=False)
        for p in (self.t2i, self.i2i):
            p.set_progress_bar_config(disable=True)
        self.steps = []

    def _cb(self, pipe, i, t, kw):
        _sync()
        self.steps.append(time.perf_counter())
        return kw

    def _emb(self, e, cfg):
        pe, ne, pp, npp = (x.to(self.a.device) for x in e)
        kw = dict(prompt_embeds=pe, pooled_prompt_embeds=pp, guidance_scale=cfg)
        if cfg > 1:
            kw.update(negative_prompt_embeds=ne, negative_pooled_prompt_embeds=npp)
        return kw

    def _run(self, pipe, e, cfg, seed, **kw):
        g = torch.Generator("cpu").manual_seed(seed)
        _sync()
        t0 = time.perf_counter()
        self.steps = [t0]
        lat = pipe(**self._emb(e, cfg), generator=g, output_type="latent", callback_on_step_end=self._cb, **kw).images
        _sync()
        st = [round(b - a_, 2) for a_, b in zip(self.steps, self.steps[1:])]
        return lat.float(), time.perf_counter() - t0, st

    def decode(self, lat):
        self.h.release_vram()          # drop resident int8 layers; they are re-picked on the next UNet call
        _sync(); t0 = time.perf_counter()
        img = to_pil(self.vae.decode(lat))
        _sync()
        return img, time.perf_counter() - t0

    def txt2img(self, e, seed):
        a = self.a
        lat, sec, st = self._run(self.t2i, e, a.cfg, seed, num_inference_steps=a.steps, height=a.height, width=a.width)
        img, dsec = self.decode(lat)
        return img, {"denoise_s": round(sec, 2), "step_s": st, "decode_s": round(dsec, 2)}

    def img2img(self, e, img, seed, strength, steps):
        self.h.release_vram()
        _sync(); t0 = time.perf_counter()
        lat0 = self.vae.encode(from_pil(img))
        _sync(); esec = time.perf_counter() - t0
        lat, sec, st = self._run(self.i2i, e, self.a.cfg, seed, image=lat0, strength=strength, num_inference_steps=steps)
        out, dsec = self.decode(lat)
        return out, {"encode_s": round(esec, 2), "denoise_s": round(sec, 2), "step_s": st, "decode_s": round(dsec, 2)}

    def enhance(self, e, img, seed):
        """Enhance: Lanczos upscale (x enhance_scale, rounded to /32) -> img2img at low strength, same store."""
        from PIL import Image
        a = self.a
        W, H = (int(round(v * a.enhance_scale / 32)) * 32 for v in img.size)
        t0 = time.perf_counter()
        up = img.resize((W, H), Image.LANCZOS)
        out, r = self.img2img(e, up, seed, a.enhance_strength, a.enhance_steps)
        r["enhance_total_s"] = round(time.perf_counter() - t0, 2)
        r["size"] = "%dx%d" % (W, H)
        return out, r


# ---------------------------------------------------------------------------------------------------------- main
def _peak():
    return {"peak_vram_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
            "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--lora", default=LORA, help="LoRA .safetensors fused before patching; 'none' for plain base")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--prompt", default="a red bicycle against a brick wall")
    ap.add_argument("--prompt-file", default="", help="one prompt per line (overrides --prompt)")
    ap.add_argument("--negative", default="", help="only used when --cfg > 1")
    ap.add_argument("--steps", type=int, default=None, help="default 4 with a Lightning LoRA, else 20")
    ap.add_argument("--cfg", type=float, default=None, help="default 1 (Lightning) / 7")
    ap.add_argument("--sampler", choices=["euler", "dpmpp"], default=None, help="default euler-trailing (Lightning) / dpmpp karras")
    ap.add_argument("--seed", type=int, default=1002)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--vae", choices=["tiny", "full"], default="tiny", help="tiny = TAESDXL; full = checkpoint VAE, tiled fp32")
    ap.add_argument("--init-image", default="", help="img2img source (resized to --width x --height)")
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--enhance", action="store_true", help="also run Enhance on each output")
    ap.add_argument("--enhance-scale", type=float, default=1.5)
    ap.add_argument("--enhance-strength", type=float, default=0.3)
    ap.add_argument("--enhance-steps", type=int, default=8, help="schedule length; int(strength x steps) actually run")
    ap.add_argument("--convs", action="store_true", help="also run ResBlock convs on int8 (more drift)")
    ap.add_argument("--skip", default="", help="comma-separated layer patterns kept on the normal path")
    ap.add_argument("--no-int8-attn", action="store_true", help="all attention on stock SDPA")
    ap.add_argument("--no-collapse-padding", action="store_true", help="do not fold identical trailing pad rows of "
                    "cross-attention keys into one key (exact; on SDXL the CLIP pad rows differ, so it rarely folds)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="pascals_layer_sdxl.png", help="file, or a directory for several prompts")
    ap.add_argument("--report", default="", help="write timings JSON here")
    a = ap.parse_args()
    a.lora = None if a.lora in ("", "none") else os.path.expanduser(a.lora)
    light = a.lora is not None and "lightning" in os.path.basename(a.lora).lower()
    a.steps = a.steps or (4 if light else 20)
    a.cfg = a.cfg if a.cfg is not None else (1.0 if light else 7.0)
    a.sampler = a.sampler or ("euler" if light else "dpmpp")
    a.skip_list = [p for p in a.skip.split(",") if p.strip()]
    prompts = [l.strip() for l in open(a.prompt_file) if l.strip()] if a.prompt_file else [a.prompt]

    ok, why = pascals_layer.support_status(a.device)
    print("Pascal's Layer:", why)
    if not ok:
        raise SystemExit("unsupported GPU")
    T0 = time.perf_counter()
    P = paths(a)
    TIMES["store_from_cache"] = os.path.exists(P["store"])
    unet, h = load_unet(a, P)
    embeds = encode_prompts(a, P, prompts)
    R = Runner(a, P, unet, h)
    TIMES["ready_s"] = round(time.perf_counter() - T0, 1)
    print("ready in %.1f s" % TIMES["ready_s"])
    many = len(prompts) > 1 or os.path.isdir(a.out)
    if many:
        os.makedirs(a.out, exist_ok=True)
    runs = []
    for i, p in enumerate(prompts):
        base = os.path.join(a.out, "%02d" % i) if many else a.out.rsplit(".", 1)[0]
        t0 = time.perf_counter()
        if a.init_image:
            from PIL import Image
            src = Image.open(a.init_image).convert("RGB").resize((a.width, a.height), Image.LANCZOS)
            img, r = R.img2img(embeds[p], src, a.seed, a.strength, a.steps)
        else:
            img, r = R.txt2img(embeds[p], a.seed)
        r["image_s"] = round(time.perf_counter() - t0, 2)
        r["store"] = dict(h.state.store.stats) if h.state.store is not None else None   # residents during this image
        img.save(base + ".png")
        r.update(prompt=p, out=base + ".png")
        print("%s: %.1f s (denoise %.1f s, steps %s, decode %.2f s)" % (p[:40], r["image_s"], r["denoise_s"], r["step_s"], r["decode_s"]))
        if a.enhance:
            eimg, er = R.enhance(embeds[p], img, a.seed)
            eimg.save(base + "_enh.png")
            r["enhance"] = er
            print("  enhance %s: %.1f s (steps %s)" % (er["size"], er["enhance_total_s"], er["step_s"]))
        runs.append(r)
    st = h.stats()
    rep = {"times": TIMES, "runs": runs, "peak": _peak(), "process_s": round(time.perf_counter() - T0, 1),
           "settings": {k: v for k, v in vars(a).items() if k != "skip_list"},
           "pl": {"store": st.get("store"), "store_layers": st.get("store_layers"), "attention": st["attention"],
                  "counts": st["counts"]}}
    print(json.dumps({"peak": rep["peak"], "times": TIMES, "pl": rep["pl"]}))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    pascals_layer.release()


if __name__ == "__main__":
    main()
