"""Pascal's Layer + diffusers (Apache-2.0): Wan 2.2 TI2V 5B text-to-video with the transformer's Linears on int8 DP4A.

    pip install diffusers transformers accelerate safetensors sentencepiece ftfy imageio-ffmpeg   # + pip install -e .
    python wan_example.py --prompt "ocean waves rolling onto a sandy beach" --out waves.mp4
    python wan_example.py --compare --out waves.mp4          # normal vs Pascal's Layer, same seed, JSON timings
    python wan_example.py --prompts-file wan_prompts.txt --compare --out-dir runs/wan
    # FastWan2.2-TI2V-5B-FullAttn (Apache-2.0, 3-step DMD distill): landscape, no CFG
    python wan_example.py --model .../FastWan2.2-TI2V-5B-FullAttn-Diffusers --dmd-steps 1000,757,522 --width 608 --height 416

Model: Wan-AI/Wan2.2-TI2V-5B-Diffusers (Apache-2.0; downloaded, not redistributed). --model takes a local dir or repo id.

Built for a 4 GB Pascal card on a 16 GB-RAM box (GTX 1050 Ti laptop). What does what:
  1. Text: umT5-XXL (~11 GB bf16) runs on the CPU, once per prompt; embeddings are cached in --embeds-dir, then the
     text encoder is freed before the transformer loads (both don't fit in 16 GB RAM at once).
  2. Transformer (5.0 B params, 4.91 B of them in the 30 blocks' Linears):
     - patched: loaded bf16 on the CPU, patch() quantizes every block Linear (cross-attn K/V included) into the
       pinned int8 host store (~4.6 GB) and streams it to the GPU each step. keep_originals=False drops the bf16
       copies (no room for them). Everything left (embeddings, norms, modulation tables, proj_out, ~0.1 B params)
       goes to the GPU as fp32: Pascal has no fast fp16/bf16 math, and the int8 kernels take fp32 activations.
     - normal: bf16 storage, fp32 compute (diffusers layerwise casting) + block-level group offload (one block on the
       GPU at a time, streamed from CPU RAM). Same compute dtype as the patched run, so the A/B isolates int8.
  3. Decode: --vae tiny (default) = TAEW2.2 tiny decoder (madebyollin/taehv, MIT; vendored taehv.py, weights auto-
     downloaded), ~2 s for a 2 s clip; --vae light = lighttaew2_2 (lightx2v, Apache-2.0), same speed, a bit sharper;
     --vae full = Wan 2.2 VAE for finals (~150 s; decoder only on the GPU, fp16, 2 tiles of 320x416).
Defaults = small test clip like the ComfyUI baseline (289 s, no Pascal's Layer): 49 frames (2 s @ 24 fps),
416x608 (WxH), 20 steps, CFG 5, UniPC.
"""
import argparse, gc, hashlib, json, os, time
import torch

import pascals_layer

# Wan's standard negative prompt (model card / ComfyUI template). Generic quality terms only.
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
           "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

# Default skip list. With the DiT block names (`blocks.N.`) the core only considers Linears inside the 30 blocks, so
# the patterns below are already off the int8 path by name; they are listed so the choice is explicit and survives a
# future core that looks wider:
#   condition_embedder  timestep MLP (time_embedder) + time_proj (3072 -> 6*3072 modulation; with expand_timesteps it
#                       runs on every token) + text_embedder (umT5 4096 -> 3072). These set every block's
#                       shift/scale/gate; int8 error here multiplies through all 30 blocks. Cheap (0.09 B params).
#   proj_out            final 3072 -> 192 head; 192 % 128 != 0 so not kernel-eligible anyway; last layer = most
#                       visible error.
#   patch_embedding     Conv3d (not a Linear; listed for clarity).
# Not skipped: all 10 Linears in each block (attn1 q/k/v/out, attn2 q/k/v/out, ffn up/down). Cross-attn K/V see
# 512 umT5 tokens (M=512), plenty for DP4A, so cross_kv=True. If the A/B shows drift, try adding "blocks.0.*" and
# "blocks.29.*" (first/last block), then "attn2" (text conditioning) before anything else.
DEFAULT_SKIP = "condition_embedder,proj_out,patch_embedding"

# Attention: diffusers' WanAttnProcessor -> dispatch_attention_fn -> native backend ->
# torch.nn.functional.scaled_dot_product_attention(query=..., key=..., value=...) looked up at call time, so the
# core's SDPA hook sees Wan's attention calls (no masks: attn1 self, attn2 cross over 512 text tokens). Wan 5B's
# head_dim is 128 (3072 / 24 heads); the DP4A attention has a D=128 kernel since 2026-10-25 (tests/test_attn_gpu.py:
# cos >= 0.9996 vs fp32 SDPA on Wan shapes, 2.9x self / 2.0x cross vs stock fp32 SDPA on the 1050 Ti), so int8
# attention is on by default here for SELF-attention only: --attn-skip defaults to attn2 (cross-attention on stock SDPA;
# int8 cross over 512 text tokens measured 11-33% relative error and streaked the waves clip, NOTES 2026-10-25).
# --attn-skip '' puts cross back on int8; --no-int8-attn sends all attention to stock SDPA.
# Since the xattn branch the core's SDPA hook collapses the ~485 identical umT5 pad rows of every attn2 call into one
# key with a +log(count) bias (exact; attn.collapse_padding) and runs stock fp32 SDPA on the 23-127 rows left, whatever
# --attn-skip says, so cross-attention costs ~1/8 of before and has no int8 error. --no-collapse-padding restores the
# full 512-key calls (then --attn-skip decides int8 vs stock, as above).


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_prompts(model, prompts, neg, embeds_dir, max_len=512):
    """umT5 on the CPU (bf16). Returns {prompt: (pos, neg)} CPU tensors; cached on disk by prompt hash."""
    os.makedirs(embeds_dir, exist_ok=True)
    out, todo = {}, []
    for p in prompts:
        f = os.path.join(embeds_dir, hashlib.sha1((p + "\0" + neg).encode()).hexdigest()[:16] + ".pt")
        if os.path.exists(f):
            out[p] = torch.load(f)
        else:
            todo.append((p, f))
    if not todo:
        return out
    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers import WanPipeline
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(model, subfolder="text_encoder", torch_dtype=torch.bfloat16).eval()
    pipe = WanPipeline.from_pretrained(model, tokenizer=tok, text_encoder=te, transformer=None, vae=None, scheduler=None)
    print("text encoder loaded on CPU in %.0f s" % (time.perf_counter() - t0))
    with torch.inference_mode():
        for p, f in todo:
            t0 = time.perf_counter()
            pe, ne = pipe.encode_prompt(p, negative_prompt=neg, do_classifier_free_guidance=True,
                                        max_sequence_length=max_len, device=torch.device("cpu"), dtype=torch.float32)
            out[p] = (pe.contiguous(), ne.contiguous())
            torch.save(out[p], f)
            print("encoded (%.0f s): %s" % (time.perf_counter() - t0, p[:60]))
    del pipe, te, tok
    _free()
    return out


def _fp32_except_block_linears(tr):
    """Small non-Linear params (norms, scale_shift_table, embeddings) to fp32 so no op falls into bf16 on Pascal."""
    for name, m in tr.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith("blocks."):
            continue
        for k, p in list(m.named_parameters(recurse=False)):
            if p.is_floating_point() and p.dtype != torch.float32:
                setattr(m, k, torch.nn.Parameter(p.data.float(), requires_grad=False))
        for k, b in list(m.named_buffers(recurse=False)):
            if b.is_floating_point() and b.dtype != torch.float32:
                m.register_buffer(k, b.float())


def store_cache_path(model, skip, cache_dir):
    """Store cache key: the transformer shards' names/sizes/mtimes + skip list + cross_kv."""
    import glob
    tdir = os.path.join(model, "transformer")
    ident = [(os.path.basename(f), os.path.getsize(f), int(os.path.getmtime(f)))
             for f in sorted(glob.glob(os.path.join(tdir, "*.safetensors")))]
    key = hashlib.sha1(repr((ident, sorted(skip), "cross_kv")).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, "wan22-ti2v-5b-%s.pt" % key)


TIMES = {}


def load_transformer(model, mode, device, skip, group_blocks, int8_attn=True, store_cache=None, attn_skip=(),
                     ffn_chunk=0, ffn_headroom=300, draft=None, collapse_padding=True):
    from diffusers import WanTransformer3DModel
    t0 = time.perf_counter()
    h = None
    if mode == "patched":
        # Lean load: never materialize the 5 B-param model in RAM (bf16 copy 10 GB + 4.6 GB pinned store thrashed swap
        # on a 16 GB laptop). Meta skeleton; the ~0.1 B params outside the store are read from the shards as fp32;
        # the store quantizes each block Linear straight from the (mmapped) fp32 shards on the GPU.
        import glob
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from safetensors import safe_open
        tdir = os.path.join(model, "transformer")
        shards = sorted(glob.glob(os.path.join(tdir, "*.safetensors")))
        with init_empty_weights():
            tr = WanTransformer3DModel.from_config(WanTransformer3DModel.load_config(tdir)).eval()
        stored = {n for n, _ in pascals_layer.store.eligible_linears(
            tr, pascals_layer.engine.split_patterns(skip), cross_kv=True)}
        n_small = 0
        ts = time.perf_counter()
        for f in shards:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    if k.rsplit(".", 1)[0] in stored:
                        continue
                    set_module_tensor_to_device(tr, k, "cpu", value=fh.get_tensor(k).float())
                    n_small += 1
        TIMES["small_params_s"] = round(time.perf_counter() - ts, 1)
        cached = bool(store_cache and os.path.exists(store_cache))
        ts = time.perf_counter()
        h = pascals_layer.patch(tr, skip=skip, device=device, cross_kv=True, attention=int8_attn, keep_originals=False,
                                source=shards, store_cache=store_cache,
                                attention_skip=attn_skip, draft=draft, collapse_padding=collapse_padding)
        TIMES["store_s"] = round(time.perf_counter() - ts, 1)
        if ffn_chunk:
            h.chunk_ffn(ffn_chunk, ffn_headroom)
        TIMES["store_from_cache"] = cached and h.state.store.from_source == 0
        TIMES["store_cache"] = store_cache
        left = [n for n, p in list(tr.named_parameters()) + list(tr.named_buffers()) if p.is_meta]
        if left:
            raise RuntimeError("weights missing after lean load: %s" % left[:5])
        _free()
        tr.to(device=device, dtype=torch.float32)      # only placeholders + ~0.1 B small params left to move
        # block Linears kept off the store by --skip (e.g. attn2.to_q): fp16 storage on the GPU, fp32 compute
        # (half the VRAM of fp32; Pascal has no fast fp16 math, so the matmul itself stays fp32)
        n_half = 0
        for name, m in tr.named_modules():
            if isinstance(m, torch.nn.Linear) and name.startswith("blocks.") and name not in stored:
                m.weight = torch.nn.Parameter(m.weight.data.half(), requires_grad=False)
                m.forward = (lambda mm: lambda x: torch.nn.functional.linear(
                    x, mm.weight.float(), mm.bias))(m)
                n_half += 1
        if n_half:
            print("%d skipped block Linears: fp16 storage, fp32 compute" % n_half)
        print("lean load: %d small tensors fp32, %d Linears in the store" % (n_small, len(stored)))
    else:
        tr = WanTransformer3DModel.from_pretrained(model, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
        _fp32_except_block_linears(tr)
        tr.enable_layerwise_casting(storage_dtype=torch.bfloat16, compute_dtype=torch.float32,
                                    skip_modules_pattern=("patch_embedding", "condition_embedder", "norm", "proj_out",
                                                          "scale_shift_table"))
        kw = dict(onload_device=torch.device(device), offload_device=torch.device("cpu"), offload_type="block_level",
                  num_blocks_per_group=group_blocks, use_stream=True)
        try:
            tr.enable_group_offload(low_cpu_mem_usage=True, **kw)   # pin per group on the fly: 16 GB RAM box
        except TypeError:
            tr.enable_group_offload(**kw)
    print("%s transformer ready in %.0f s" % (mode, time.perf_counter() - t0))
    return tr, h


def make_pipe(model, tr, vae, flow_shift):
    """from_pretrained (not the constructor) so model_index.json's expand_timesteps=True (TI2V per-token timesteps)
    applies. The VAE is passed for its scale factors (16x spatial, 4x temporal) and stays on the CPU until decode."""
    from diffusers import WanPipeline, UniPCMultistepScheduler
    # vae=None: the VAE loads only for decode; Wan 2.2 VAE factors set by hand (pipe defaults are 8x / 4x)
    sched = UniPCMultistepScheduler.from_pretrained(model, subfolder="scheduler")
    if flow_shift:
        sched = UniPCMultistepScheduler.from_config(sched.config, flow_shift=flow_shift)
    pipe = WanPipeline.from_pretrained(model, tokenizer=None, text_encoder=None, transformer=tr, vae=vae, scheduler=sched)
    if vae is None:
        pipe.vae_scale_factor_spatial, pipe.vae_scale_factor_temporal = 16, 4
    assert pipe.config.expand_timesteps and pipe.vae_scale_factor_spatial == 16
    return pipe


def dmd_sample(tr, pe, a, generator, device, img_cond=None):
    """Few-step DMD sampler (FastVideo's DmdDenoisingStage for the non-causal Wan pipeline, ported; FastVideo is
    Apache-2.0, github.com/hao-ai-lab/FastVideo pipelines/basic/wan/stages/dmd.py). For FastWan2.2-TI2V-5B:
    timesteps [1000, 757, 522], no CFG (positive prompt only, one forward per step). Each step: the model predicts the
    flow velocity v at the raw timestep t; x0 = x_t - sigma_t * v (sigma looked up nearest-t in a 1000-entry
    FlowMatchEuler table with shift 8 = FastVideo's DMD_TRAINING_NOISE_SHIFT, so sigma_t ~= t / 1000); if not the last
    step, re-noise x0 with fresh Gaussian noise to the next t: x = (1 - sigma) * x0 + sigma * noise.

    img_cond (optional): I2V. A single-latent-frame condition tensor (1, z_dim, 1, h, w), already mean/std
    normalised like the transformer's own latents (see encode_image_condition). Ported from diffusers'
    WanImageToVideoPipeline expand_timesteps path (TI2V-5B has no CLIP image encoder; the image is VAE-encoded
    and spliced in as the clean first latent frame): each step, the transformer sees
    hidden_states = (1 - mask) * cond + mask * x  (mask is 0 at frame 0, 1 elsewhere, so frame 0 = the image,
    the rest = the evolving noisy latents), and a per-token timestep that is 0 at frame-0 tokens (already clean)
    and t elsewhere. The DMD x0/re-noise update still runs on the raw (unconditioned) x, matching
    diffusers' scheduler.step(noise_pred, t, latents) call on `latents`, not `latent_model_input` -- frame 0 of x
    is discarded and overwritten by the blend every step, so its exact value never matters. After the loop, the
    final latents get one more clean blend so frame 0 is exactly the image's latent, not a denoised guess at it."""
    ts_list = [int(x) for x in a.dmd_steps.split(",") if x.strip()]
    n, shift = 1000, a.dmd_shift
    grid = torch.linspace(1, n, n, dtype=torch.float64).flip(0) / n
    sig_tab = shift * grid / (1 + (shift - 1) * grid)
    t_tab = sig_tab * n
    sigma_of = lambda t: float(sig_tab[torch.argmin((t_tab - t).abs())])
    shape = (1, tr.config.in_channels, (a.frames - 1) // 4 + 1, a.height // 16, a.width // 16)
    x = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)    # = diffusers prepare_latents
    seq = shape[2] * (shape[3] // 2) * (shape[4] // 2)
    cond = mask = None
    if img_cond is not None:
        cond = img_cond.to(device=device, dtype=torch.float32)   # (1, c, 1, h, w): broadcasts over frame dim
        mask = torch.ones((1, 1, shape[2], shape[3], shape[4]), dtype=torch.float32, device=device)
        mask[:, :, 0] = 0
    for i, t in enumerate(ts_list):
        if mask is not None:
            x_in = (1 - mask) * cond + mask * x
            ts = (mask[0][0][:, ::2, ::2] * float(t)).flatten().unsqueeze(0)   # frame-0 tokens see t=0 ("clean")
        else:
            x_in = x
            ts = torch.full((1, seq), float(t), device=device)      # TI2V expand_timesteps, text-only: same t per token
        v = tr(hidden_states=x_in, timestep=ts, encoder_hidden_states=pe, return_dict=False)[0]
        x0 = (x.double() - sigma_of(t) * v.double()).float()
        if i < len(ts_list) - 1:
            noise = torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
            s = sigma_of(ts_list[i + 1])
            x = (1 - s) * x0 + s * noise
        else:
            x = x0
    if mask is not None:
        x = (1 - mask) * cond + mask * x
    return x


def _sigma_fn(shift, n=1000):
    """DMD sigma lookup (same table as dmd_sample): nearest-t in a shift-`shift` FlowMatchEuler table."""
    grid = torch.linspace(1, n, n, dtype=torch.float64).flip(0) / n
    sig_tab = shift * grid / (1 + (shift - 1) * grid)
    t_tab = sig_tab * n
    return lambda t: float(sig_tab[torch.argmin((t_tab - t).abs())])


def enhance_dims(h, w, scale):
    """Draft pixel H, W -> enhanced H, W: x scale, rounded half-up to a multiple of 32 (VAE 16x * patch 2x).
    608x416 at 1.5 -> 928x640 (W x H; 7540 tokens at 49 frames vs 3211 for the draft)."""
    r = lambda v: max(32, int(v * scale / 32 + 0.5) * 32)
    return r(h), r(w)


def enhance_timesteps(a):
    """--enhance-t T --enhance-steps N -> [T, then the draft's DMD timesteps below T, then halving] cut to N.
    FastWan (1000,757,522): T=522 N=1 -> [522]; T=757 N=2 -> [757, 522]."""
    base = [int(x) for x in (a.dmd_steps or "1000,757,522").split(",") if x.strip()]
    ts = [a.enhance_t] + [t for t in base if t < a.enhance_t]
    while len(ts) < a.enhance_steps:
        ts.append(max(1, ts[-1] // 2))
    return ts[:a.enhance_steps]


def encode_full_video(a, px, device):
    """Full Wan 2.2 VAE ENCODER re-encode for --enhance-encoder full (the default). Fixes the tiny encoder's
    dark-edge halo on bright edges: proven by elimination -- latent mode (no VAE at all) has no halo, and a
    full-VAE DECODE of the pixel-mode result still shows the halo, so the tiny ENCODER (TAEW2.2) was adding it.

    Only vae.encoder + vae.quant_conv go to the GPU, same split as encode_image_condition: the 555 M-param decoder
    never loads. Spatial tiling (enable_tiling, same DEFAULT_TILE as full decode) keeps VRAM bounded; time is
    already chunked internally by AutoencoderKLWan._encode (causal: 1 then +4 frames per step, feature cache), so
    no frame loop is needed here. fp32 (Pascal has no fast fp16 math; the encoder is small -- 150 M params -- so
    fp32 fits easily even tiled at ENHANCE sizes).

    px: NTCHW pixels in [0, 1] (the tae path's bicubic-upscaled frames). Returns normalised NCTHW latents (CPU,
    float32) in the same (latent - latents_mean) / latents_std convention as encode_image_condition and the
    draft latents the transformer produces -- i.e. what decode_tiny's taew2_2 path and decode()'s de-normalise
    (lat * std + mean) both expect on the other side."""
    from diffusers import AutoencoderKLWan
    dtype = torch.float32
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=dtype)
    _tiling(vae, DEFAULT_ENCODE_TILE)          # decode's --vae-tile OOMs here; the encoder needs a much smaller tile
    vae.encoder.to(device); vae.quant_conv.to(device)
    x = px.permute(0, 2, 1, 3, 4).mul(2).sub(1).to(device=device, dtype=dtype)   # NTCHW [0,1] -> NCTHW [-1,1]
    with torch.inference_mode():
        try:
            dist = vae.encode(x).latent_dist
        except torch.cuda.OutOfMemoryError:
            vae.encoder.to("cpu"); vae.quant_conv.to("cpu"); del vae, x; _free()
            raise
        latent = dist.mode() if hasattr(dist, "mode") else dist.sample()
        zd = vae.config.z_dim
        mean = torch.tensor(vae.config.latents_mean).view(1, zd, 1, 1, 1).to(latent)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, zd, 1, 1, 1).to(latent)
        out = (latent - mean) * std
    out = out.float().cpu().contiguous()
    vae.encoder.to("cpu"); vae.quant_conv.to("cpu")
    del vae, x, latent
    _free()
    return out


def upscale_latents(a, lat, H, W, tae=None):
    """Draft latents (1, 48, T, h, w) -> latents at H x W pixels.
      latent: bicubic on the latents per frame (no VAE; softer, the re-noise has to invent the detail)
      pixel : tiny-decode (TAEW2.2) -> bicubic in pixel space -> re-encode. Same idea as an image
              upscale-then-img2img; costs ~a few s (tiny encoder) to ~tens of s (full encoder) on the GPU, needs
              the GPU free of the transformer. --enhance-encoder selects the re-encode step: 'full' (default) uses
              the real Wan 2.2 VAE encoder (no halo, see encode_full_video); 'tiny' uses TAEW2.2's encoder (faster,
              has a thin dark-edge halo on bright edges)."""
    import torch.nn.functional as F
    lat = lat.float()
    if a.enhance_mode == "latent":
        b, c, t, h, w = lat.shape
        x = lat.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = F.interpolate(x, size=(H // 16, W // 16), mode="bicubic", align_corners=False)
        return x.reshape(b, t, c, H // 16, W // 16).permute(0, 2, 1, 3, 4).contiguous()
    tae = tae or load_tiny_vae("tiny", "")
    tae.to(a.device)
    with torch.inference_mode():
        z = lat.to(a.device).permute(0, 2, 1, 3, 4)                        # NTCHW, normalised (taew2_2 convention)
        try:
            px = tae.decode_video(z, parallel=True, show_progress_bar=False)  # [0, 1], N T 3 h w
        except torch.cuda.OutOfMemoryError:
            _free(); px = tae.decode_video(z, parallel=False, show_progress_bar=False)
        n_f = px.shape[1]
        up = torch.empty((1, n_f, 3, H, W), dtype=torch.float32, device=a.device)
        for i in range(n_f):                                              # frame by frame: VRAM
            up[:, i] = F.interpolate(px[:, i], size=(H, W), mode="bicubic", align_corners=False).clamp_(0, 1)
        del px; _free()
        if a.enhance_encoder != "full":
            try:
                zz = tae.encode_video(up, parallel=True, show_progress_bar=False)
            except torch.cuda.OutOfMemoryError:
                _free(); zz = tae.encode_video(up, parallel=False, show_progress_bar=False)
            out = zz.permute(0, 2, 1, 3, 4).float().cpu().contiguous()
    tae.to("cpu"); _free()                      # off the GPU before the full encoder (if used) needs the room
    if a.enhance_encoder == "full":
        out = encode_full_video(a, up.cpu(), a.device)
    del up
    if out.shape[2] != lat.shape[2]:
        raise RuntimeError("re-encode gave %d latent frames, draft has %d" % (out.shape[2], lat.shape[2]))
    return out


def _tile_spans(n, tiles, overlap):
    """Split latent length n into `tiles` even-sized, even-aligned spans overlapping by >= overlap."""
    if tiles <= 1:
        return [(0, n)]
    size = -(-(n + (tiles - 1) * overlap) // tiles)
    size += size % 2
    starts = [round(i * (n - size) / (tiles - 1)) for i in range(tiles)]
    return [(s - s % 2, s - s % 2 + size) for s in starts]


def _ramp(n, lo, hi, overlap):
    """1-D blend weight for a tile span: linear ramps over `overlap` at edges that touch another tile."""
    w = torch.ones(n)
    k = max(1, overlap)
    r = (torch.arange(k, dtype=torch.float32) + 1) / (k + 1)
    if lo:
        w[:k] = torch.minimum(w[:k], r)
    if hi:
        w[-k:] = torch.minimum(w[-k:], r.flip(0))
    return w


def model_v(tr, x, t, pe, tiles=(1, 1), overlap=6, frame0_mask=None):
    """Flow velocity at timestep t. One scalar timestep (TI2V text-only = same t for every token, so the per-token
    expand_timesteps tensor is not needed: saves the (tokens x 6 x 3072) fp32 modulation tensor, ~0.55 GB at 7.5k
    tokens). tiles=(rows, cols) > 1: MultiDiffusion-style spatial tiles (each tile a full-length clip crop, even
    latent dims for the 2x2 patch), velocities blended with linear ramps over the overlap.

    frame0_mask (optional, I2V): (1, 1, T, H, W) tensor, 0 at frame-0 tokens / 1 elsewhere, aligned with x's T, H,
    W. When given, the per-token timestep is t * frame0_mask instead of a flat scalar (frame-0 tokens are "clean",
    timestep 0), cropped the same way as x for tiling."""
    def ts_for(mask_crop):
        if mask_crop is None:
            return torch.full((1,), float(t), device=x.device)
        return (mask_crop[0][0][:, ::2, ::2] * float(t)).flatten().unsqueeze(0)
    if tiles == (1, 1):
        ts = ts_for(frame0_mask)
        return tr(hidden_states=x, timestep=ts, encoder_hidden_states=pe, return_dict=False)[0]
    H, W = x.shape[-2:]
    acc = torch.zeros_like(x); wsum = torch.zeros((1, 1, 1, H, W), device=x.device)
    for (y0, y1) in _tile_spans(H, tiles[0], overlap):
        for (x0, x1) in _tile_spans(W, tiles[1], overlap):
            ts = ts_for(frame0_mask[..., y0:y1, x0:x1] if frame0_mask is not None else None)
            v = tr(hidden_states=x[..., y0:y1, x0:x1].contiguous(), timestep=ts, encoder_hidden_states=pe,
                   return_dict=False)[0]
            wy = _ramp(y1 - y0, y0 > 0, y1 < H, overlap); wx = _ramp(x1 - x0, x0 > 0, x1 < W, overlap)
            w = (wy[:, None] * wx[None, :]).to(x.device).view(1, 1, 1, y1 - y0, x1 - x0)
            acc[..., y0:y1, x0:x1] += v * w; wsum[..., y0:y1, x0:x1] += w
            del v
    return acc / wsum


def enhance_sample(tr, h, pe, x_up, a, generator, device, img_cond=None):
    """ENHANCE (the video version of the image upscale + re-sample): the upscaled draft latents x_up are
    re-noised to --enhance-t (x = (1 - sigma) * x_up + sigma * noise, sigma ~= t / 1000) and finished with
    --enhance-steps DMD steps (same x0 = x - sigma * v / re-noise rule as dmd_sample) at the new size, on the same
    patched transformer + int8 store. h.release_vram() first: the store re-traces at the bigger token count and
    re-picks how many int8 layers stay resident. Tiles: --enhance-tiles RxC, or 'auto' = whole frame, falling back
    to 1x2 then 2x2 tiles on CUDA OOM. Returns (latents, info).

    img_cond (optional, I2V): the image's latent condition re-encoded at this enhanced resolution (see
    encode_image_condition), blended back in as the clean frame-0 latent at every step -- same recipe as
    dmd_sample, so the enhanced clip's first frame stays the actual input image rather than drifting during the
    re-noise/re-denoise."""
    sigma_of = _sigma_fn(a.dmd_shift)
    ts_list = enhance_timesteps(a)
    x_up = x_up.to(device, torch.float32)
    noise = torch.randn(x_up.shape, generator=generator, dtype=torch.float32).to(device)
    s0 = sigma_of(ts_list[0])
    x = (1 - s0) * x_up + s0 * noise
    del noise
    cond = frame0_mask = None
    if img_cond is not None:
        cond = img_cond.to(device=device, dtype=torch.float32)
        frame0_mask = torch.ones((1, 1, x.shape[2], x.shape[3], x.shape[4]), dtype=torch.float32, device=device)
        frame0_mask[:, :, 0] = 0
    if a.enhance_tiles == "auto":
        plans = [(1, 1), (1, 2), (2, 2)]
    else:
        r, c = (int(v) for v in a.enhance_tiles.lower().split("x"))
        plans = [(r, c)]
    info = {"timesteps": ts_list, "sigma0": round(s0, 4), "shape": list(x.shape),
            "tokens": x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2), "oom_retries": []}
    if h is not None:
        h.release_vram()
        # extra VRAM headroom for the resident pick at the bigger token count: with only patch()'s 256 MB the
        # second whole-frame step at 7.5k tokens OOMed after residents were re-picked (measured, 757x2 run)
        fn = h.state.resident_budget_fn
        if callable(fn) and a.enhance_headroom > 0 and not getattr(fn, "_pl_enh", False):
            extra = a.enhance_headroom << 20
            wrapped = lambda: max(0, fn() - extra)
            wrapped._pl_enh = True
            h.state.resident_budget_fn = wrapped
    for pi, tiles in enumerate(plans):
        try:
            xi, t_step = x, []
            for i, t in enumerate(ts_list):
                _sync(); t0 = time.perf_counter()
                x_in = (1 - frame0_mask) * cond + frame0_mask * xi if frame0_mask is not None else xi
                v = model_v(tr, x_in, t, pe, tiles, a.enhance_overlap, frame0_mask)
                x0 = (xi.double() - sigma_of(t) * v.double()).float()
                del v
                if i < len(ts_list) - 1:
                    s = sigma_of(ts_list[i + 1])
                    xi = (1 - s) * x0 + s * torch.randn(x0.shape, generator=generator, dtype=torch.float32).to(device)
                else:
                    xi = x0
                _sync(); t_step.append(round(time.perf_counter() - t0, 2))
            if frame0_mask is not None:
                xi = (1 - frame0_mask) * cond + frame0_mask * xi
            info.update(tiles="%dx%d" % tiles, step_s=t_step)
            return xi, info
        except torch.cuda.OutOfMemoryError:
            if pi == len(plans) - 1:
                raise
            info["oom_retries"].append("%dx%d" % tiles)
            print("enhance: CUDA OOM at tiles %dx%d, retrying with %dx%d" % (tiles + plans[pi + 1]))
            xi = v = x0 = None
            if h is not None:
                h.release_vram()
            _free()


def _tiling(vae, spec):
    """spec 'H,W,strideH,strideW' in pixels; '' = diffusers default (256, stride 192)."""
    kw = {}
    if spec:
        h, w, sh, sw = (int(x) for x in spec.split(","))
        kw = dict(tile_sample_min_height=h, tile_sample_min_width=w, tile_sample_stride_height=sh,
                  tile_sample_stride_width=sw)
    vae.enable_tiling(**kw); vae.enable_slicing()


TAEW_URL = "https://raw.githubusercontent.com/madebyollin/taehv/011dfc2112197741c540e0bdd5b7b67bcc930771/taew2_2.pth"
TAEW_SHA256 = "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a"
LIGHT_URL = ("https://huggingface.co/lightx2v/Autoencoders/resolve/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e/"
             "lighttaew2_2.safetensors")
LIGHT_SHA256 = "10124099e0c9864db4e6bcd0f09d822282753e553d344fcf2748cf50140ba16a"
DEFAULT_TILE = "320,416,288,384"   # full VAE: 2 tiles at 416x608; 150 s vs 192 s for diffusers' 256/192 default
# full VAE ENCODER tile (encode_full_video): the decode tile above OOMs on encode -- the encoder's full-resolution
# early layers hold much bigger activations per pixel than the decoder's. 128x128/96x96 measured 1.7-2.0 GB peak
# at 640x928x49 frames (plenty of headroom on 4 GB); bigger tiles (160, 192) measured about the same wall time
# (~100 s, dominated by the 13 causal time-chunks per tile, not tile count), so there's no speed reason to grow it.
DEFAULT_ENCODE_TILE = "128,128,96,96"


def load_tiny_vae(kind="tiny", path=""):
    """Tiny decoders for the Wan 2.2 5B latent space (48 ch, 16x/4x), same TAEHV architecture:
      tiny  = taew2_2 (madebyollin/taehv, MIT)
      light = lighttaew2_2 (lightx2v/Autoencoders, Apache-2.0; distilled from taew2_2, closer to the full VAE)
    Weights cached under ~/.cache/pascals-layer/taehv (downloaded once from a pinned commit, sha256-checked)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from taehv import TAEHV
    url, sha = (TAEW_URL, TAEW_SHA256) if kind == "tiny" else (LIGHT_URL, LIGHT_SHA256)
    path = path or os.path.expanduser("~/.cache/pascals-layer/taehv/" + url.rsplit("/", 1)[1])
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    if not os.environ.get("PL_NO_SHA") and hashlib.sha256(open(path, "rb").read()).hexdigest() != sha:
        raise SystemExit("%s sha256 mismatch (custom weights: set PL_NO_SHA=1)" % path)
    return TAEHV(path, arch_name="taew2_2").float().eval()


def decode_tiny(tae, latents, device, model=None, light=False):
    """Diffusers-normalised Wan latents (NCTHW) -> NCTHW video in [-1, 1], like vae.decode. taew2_2 takes the
    normalised latents directly (no latents_mean/std); lighttaew2_2 (lightx2v) takes the de-normalised ones
    (lat * std + mean, checked: output stats then match the full VAE). NTCHW in, [0, 1] out. fp32: Pascal's fp16 is
    1/64 rate."""
    tae.to(device)
    lat = latents.to(device, torch.float32)
    if light:
        cfg = json.load(open(os.path.join(model, "vae", "config.json")))
        zd = lat.shape[1]
        lat = lat * torch.tensor(cfg["latents_std"]).view(1, zd, 1, 1, 1).to(lat) \
            + torch.tensor(cfg["latents_mean"]).view(1, zd, 1, 1, 1).to(lat)
    lat = lat.permute(0, 2, 1, 3, 4)
    with torch.inference_mode():
        try:
            x = tae.decode_video(lat, parallel=True, show_progress_bar=False)
        except torch.cuda.OutOfMemoryError:
            _free()
            x = tae.decode_video(lat, parallel=False, show_progress_bar=False)
    tae.to("cpu")
    _free()
    return x.permute(0, 2, 1, 3, 4).mul(2).sub(1)


def fit_image(path, width, height):
    """Load an image, center-crop + resize to exactly (width, height) (cover-fit, like CSS object-fit: cover).
    Returns a float32 tensor (1, 3, 1, height, width) in [-1, 1] (diffusers VideoProcessor convention)."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    sw, sh = img.size
    target_ratio = width / height
    src_ratio = sw / sh
    if src_ratio > target_ratio:                 # source wider than target: crop left/right
        new_w = int(round(sh * target_ratio))
        x0 = (sw - new_w) // 2
        img = img.crop((x0, 0, x0 + new_w, sh))
    elif src_ratio < target_ratio:                # source taller than target: crop top/bottom
        new_h = int(round(sw / target_ratio))
        y0 = (sh - new_h) // 2
        img = img.crop((0, y0, sw, y0 + new_h))
    img = img.resize((width, height), Image.LANCZOS)
    t = torch.from_numpy(__import__("numpy").array(img)).float() / 127.5 - 1.0   # HWC [0,255] -> [-1, 1]
    t = t.permute(2, 0, 1).unsqueeze(0).unsqueeze(2)       # -> (1, 3, 1, H, W)
    return t.contiguous()


def encode_image_condition(a, image_tensor, device):
    """I2V: VAE-encode a single image frame (1, 3, 1, H, W) in [-1, 1] into the normalised latent condition the
    transformer expects as its clean first frame (same convention as diffusers' WanImageToVideoPipeline
    prepare_latents for TI2V-5B: argmax/mode sample, then (latent - latents_mean) * (1 / latents_std)). Loads the
    full AutoencoderKLWan just for this (the tiny decoder has no matching encoder trained for this purpose);
    frees it again immediately, before the transformer loads, to fit Pascal's Layer's one-big-thing-at-a-time RAM
    budget. Returns a CPU float32 tensor (1, z_dim, 1, h/16, w/16)."""
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32)
    # only the encoder side needs the GPU (mirrors decode(): only the decoder goes over there); the 555 M-param
    # decoder stays on the CPU, unused -- loading the whole VAE onto a 4 GB card here OOM'd at the enhanced size
    vae.encoder.to(device); vae.quant_conv.to(device)
    with torch.inference_mode():
        img = image_tensor.to(device=device, dtype=torch.float32)
        dist = vae.encode(img).latent_dist
        latent = dist.mode() if hasattr(dist, "mode") else dist.sample()
        zd = vae.config.z_dim
        mean = torch.tensor(vae.config.latents_mean).view(1, zd, 1, 1, 1).to(latent)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, zd, 1, 1, 1).to(latent)
        cond = (latent - mean) * std
    vae.encoder.to("cpu"); vae.quant_conv.to("cpu")
    del vae
    _free()
    return cond.float().cpu().contiguous()


def get_vae(a):
    if a.vae in ("tiny", "light"):
        return load_tiny_vae(a.vae, a.tiny_vae_path)
    from diffusers import AutoencoderKLWan
    # int8: fp32 weights/activations (the kept layers + the fp32 Winograd convs; fp16 is slow on Pascal), int8 convs
    # are quantized once on the GPU in decode() and their fp32 weights dropped
    dt = torch.float32 if a.vae == "int8" else getattr(torch, a.vae_dtype)
    vae = AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=dt)
    _tiling(vae, a.vae_tile)
    return vae


def decode_any(a, vae, latents):
    if a.vae in ("tiny", "light"):
        return decode_tiny(vae, latents, a.device, a.model, a.vae == "light")
    if a.vae == "int8":
        return decode(vae, latents, a.device, torch.float32, int8=True)
    return decode(vae, latents, a.device, getattr(torch, a.vae_dtype))


VAE_INT8_STATS = {}


def decode(vae, latents, device, vae_dtype, int8=False):
    # only the decoder side goes to the GPU (decoder 555 M params; the 150 M encoder stays on the CPU). fp32 decoder
    # (2.2 GB) + tiles OOMed on 4 GB after a full denoise, so fp16 is the default.
    vae.to(dtype=vae_dtype)
    vae.decoder.to(device); vae.post_quant_conv.to(device)
    if int8 and not getattr(vae, "_pl_int8", False):
        from pascals_layer.wan_vae import patch_wan_decoder
        VAE_INT8_STATS["stats"] = patch_wan_decoder(vae, device); vae._pl_int8 = True
    lat = latents.to(device, vae_dtype)
    zd = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, zd, 1, 1, 1).to(lat)
    std = torch.tensor(vae.config.latents_std).view(1, zd, 1, 1, 1).to(lat)
    with torch.inference_mode():
        video = vae.decode(lat * std + mean, return_dict=False)[0]
    vae.to("cpu")
    _free()
    return video


def enhance_stage(a, tr, h, pe, lat_draft, tae=None, upscaled=None, img_cond=None):
    """Upscale (unless `upscaled` is given) + enhance_sample. Pixel mode needs the GPU for the tiny VAE, so the
    patched transformer's resident layers + small fp32 params step off the GPU for it (store stays pinned).
    img_cond (optional, I2V): the image's latent condition pre-encoded at the enhanced resolution."""
    dh, dw = lat_draft.shape[3] * 16, lat_draft.shape[4] * 16
    H, W = enhance_dims(dh, dw, a.enhance)
    info = {"draft_hw": [dh, dw], "enhanced_hw": [H, W], "mode": a.enhance_mode}
    _sync(); t0 = time.perf_counter()
    if upscaled is None:
        if a.enhance_mode == "pixel" and h is not None:
            h.release_vram(); tr.to("cpu"); _free()
        upscaled = upscale_latents(a, lat_draft, H, W, tae)
        if a.enhance_mode == "pixel" and h is not None:
            tr.to(a.device)
        info["upscale_s"] = round(time.perf_counter() - t0, 1)
    torch.cuda.reset_peak_memory_stats()
    _sync(); t1 = time.perf_counter()
    g = torch.Generator("cpu").manual_seed(a.seed + 1)     # own generator: --enhance and --enhance-from match
    lat, si = enhance_sample(tr, h, pe, upscaled, a, g, a.device, img_cond=img_cond)
    _sync()
    info.update(si)
    info["enhance_s"] = round(time.perf_counter() - t1, 1)
    info["peak_vram_enhance_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if h is not None:
        info["pl_stats_enhance"] = {k: v for k, v in h.stats().items() if k in ("store", "counts", "attention")}
    print("enhance:", json.dumps({k: v for k, v in info.items() if k != "pl_stats_enhance"}))
    return lat, info


def run_enhance_from(a, prompt, embeds):
    """--enhance-from draft.latents.pt: upscale first (tiny VAE alone on the GPU), then load the transformer from
    the cached store, enhance, release, decode."""
    from diffusers.video_processor import VideoProcessor
    from diffusers.utils import export_to_video
    tt0 = time.perf_counter()
    lat_draft = torch.load(a.enhance_from).float()
    dh, dw = lat_draft.shape[3] * 16, lat_draft.shape[4] * 16
    H, W = enhance_dims(dh, dw, a.enhance)
    tae = load_tiny_vae("tiny", "") if (a.enhance_mode == "pixel" or a.vae == "tiny") else None
    _sync(); t0 = time.perf_counter()
    up = upscale_latents(a, lat_draft, H, W, tae)
    upscale_s = round(time.perf_counter() - t0, 1)
    skip = [p for p in a.skip.split(",") if p.strip()]
    sc = None if a.store_cache == "none" else (a.store_cache or store_cache_path(
        a.model, skip, os.path.expanduser("~/.cache/pascals-layer/stores")))
    tl0 = time.perf_counter()
    tr, h = load_transformer(a.model, "patched", a.device, skip, a.group_blocks, not a.no_int8_attn, sc, a.attn_skip,
                             collapse_padding=not a.no_collapse_padding)
    load_s = round(time.perf_counter() - tl0, 1)
    pe = embeds[prompt][0].to(a.device)
    with torch.inference_mode():
        lat, info = enhance_stage(a, tr, h, pe, lat_draft, upscaled=up)
    info["upscale_s"] = upscale_s
    base = a.out.replace(".mp4", "")
    torch.save(lat.cpu(), base + ".latents.pt")
    pascals_layer.release(h); h = None
    tr.to("cpu"); del tr; _free()
    tv0 = time.perf_counter()
    vae = tae if (a.vae == "tiny" and tae is not None) else get_vae(a)
    vae_load_s = time.perf_counter() - tv0
    torch.cuda.reset_peak_memory_stats()
    _sync(); t2 = time.perf_counter()
    video = decode_any(a, vae, lat)
    frames = VideoProcessor(vae_scale_factor=16).postprocess_video(video.float(), output_type="np")[0]
    _sync(); t3 = time.perf_counter()
    export_to_video(frames, a.out, fps=a.fps)
    r = {"prompt": prompt, "file": a.out, "enhance_from": a.enhance_from, "transformer_load_s": load_s,
         "load_detail": dict(TIMES), "vae": a.vae, "vae_load_s": round(vae_load_s, 1), "decode_s": round(t3 - t2, 1),
         "peak_vram_decode_mb": round(torch.cuda.max_memory_allocated() / 2**20),
         "wall_s": round(t3 - tt0, 1), "enhance": info}
    print(json.dumps({k: v for k, v in r.items() if k not in ("enhance", "load_detail")}))
    return r


def run_mode(a, mode, prompts, embeds, out_paths, img_cond=None, img_cond_enh=None):
    """Load the transformer for `mode`, render every prompt, return per-prompt timings.
    img_cond/img_cond_enh (optional, I2V, single-prompt use only): pre-encoded image latent conditions at the
    draft and enhanced resolutions (see encode_image_condition / main)."""
    from diffusers.video_processor import VideoProcessor
    from diffusers.utils import export_to_video
    skip = [p for p in a.skip.split(",") if p.strip()]
    tl0 = time.perf_counter()
    sc = None
    if mode == "patched" and a.store_cache != "none":
        sc = a.store_cache or store_cache_path(a.model, skip, os.path.expanduser("~/.cache/pascals-layer/stores"))
    draft = None
    if a.draft is not None and a.draft > 0:
        # num_steps = the sampler's real step count (DMD runs use the --dmd-steps list, not --steps)
        n_sample = len(a.dmd_steps.split(",")) if a.dmd_steps else a.steps
        draft = dict(threshold=a.draft, warmup_steps=a.draft_warmup, last_steps=a.draft_last, num_steps=n_sample,
                     max_skips=a.draft_max_skips)
    tr, h = load_transformer(a.model, mode, a.device, skip, a.group_blocks, not a.no_int8_attn, sc, a.attn_skip,
                             ffn_chunk=a.ffn_chunk, ffn_headroom=a.ffn_headroom, draft=draft,
                             collapse_padding=not a.no_collapse_padding)
    dc = h.draft if h is not None else None
    if draft and dc is None:            # normal path: draft mode without the int8 patch
        dc = pascals_layer.draft_cache(tr, **draft)
    load_s = time.perf_counter() - tl0
    # VAE loads lazily at the first decode (after the store is gone for single-prompt patched runs: RAM)
    vae = None
    pipe = None if a.dmd_steps else make_pipe(a.model, tr, None, a.flow_shift)
    vp = VideoProcessor(vae_scale_factor=16)
    res = []
    try:
        for i, p in enumerate(prompts):
            pe, ne = (t.to(a.device) for t in embeds[p])
            g = torch.Generator("cpu").manual_seed(a.seed)
            if dc is not None:
                dc.reset()
            torch.cuda.reset_peak_memory_stats()
            _sync(); t0 = time.perf_counter()
            with torch.inference_mode():
                if a.dmd_steps:
                    lat = dmd_sample(tr, pe, a, g, a.device, img_cond=img_cond)
                else:
                    lat = pipe(prompt_embeds=pe, negative_prompt_embeds=ne, height=a.height, width=a.width,
                               num_frames=a.frames, num_inference_steps=a.steps, guidance_scale=a.cfg, generator=g,
                               output_type="latent").frames
            n_steps = len(a.dmd_steps.split(",")) if a.dmd_steps else a.steps
            _sync(); t1 = time.perf_counter()
            peak_denoise = torch.cuda.max_memory_allocated() / 2**20
            if h is not None and h.ffn_chunk is not None:     # chunk tuning resets the peak counter once
                peak_denoise = max(peak_denoise, h.ffn_chunk.peak_hint / 2**20)
            base = out_paths[p][mode].replace(".mp4", "")
            torch.save(lat.cpu(), base + ("_draft" if a.enhance else "") + ".latents.pt")   # decode can be redone
            # --draft stats before Enhance: its re-noise (timestep goes up) resets the cache
            dstats = None
            if dc is not None:
                dstats = dc.stats()
                print(dc.summary(), "| per slot:", {k: "%d skipped / %d computed" % (v["skipped"], v["computed"])
                                                    for k, v in dstats["slots"].items()})
            enh = None
            if a.enhance and mode == "patched":
                with torch.inference_mode():
                    lat, enh = enhance_stage(a, tr, h, pe, lat, img_cond=img_cond_enh)
                torch.save(lat.cpu(), base + ".latents.pt")
            t_enh = time.perf_counter()
            # make room for the VAE: drop resident int8 layers / move the small fp32 remainder off the GPU
            last = i == len(prompts) - 1
            stats = h.stats() if h is not None else None
            if h is not None and last:
                pascals_layer.release(h); h = None   # frees resident layers + the pinned 4.6 GB store
                tr.to("cpu")                           # small fp32 remainder off the GPU for the VAE
            elif h is not None:
                h.release_vram()
                tr.to("cpu")
            _free()
            tv0 = time.perf_counter()
            if vae is None:
                vae = get_vae(a)
            vae_load_s = time.perf_counter() - tv0
            torch.cuda.reset_peak_memory_stats()
            video = decode_any(a, vae, lat)
            frames = vp.postprocess_video(video.float(), output_type="np")[0]
            _sync(); t2 = time.perf_counter()
            export_to_video(frames, out_paths[p][mode], fps=a.fps)
            if h is not None:
                tr.to(a.device)
            r = {"prompt": p, "mode": mode, "file": out_paths[p][mode], "total_s": round(t2 - t0, 1),
                 "denoise_s": round(t1 - t0, 1), "decode_s": round(t2 - t_enh - vae_load_s, 1),
                 "vae_load_s": round(vae_load_s, 1),
                 "vae": a.vae, "s_per_step": round((t1 - t0) / n_steps, 2), "steps": n_steps, "peak_vram_denoise_mb": round(peak_denoise),
                 "peak_vram_decode_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
            if stats is not None:
                r["pl_stats"] = stats
            if enh is not None:
                r["enhance"] = enh
                r["draft_plus_enhance_s"] = round(t_enh - t0, 1)
            if dstats is not None:
                r["draft"] = dstats   # --draft step-reuse stats (key read by tests/run_gpu_validation.sh)
            print(json.dumps({k: v for k, v in r.items() if k != "pl_stats"}))
            res.append(r)
    finally:
        if dc is not None:
            dc.release()
        if h is not None:
            pascals_layer.release()
        del pipe, tr, vae
        _free()
    return {"load_s": round(load_s, 1), "load_detail": dict(TIMES), "runs": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("PL_WAN_MODEL", "models/Wan2.2-TI2V-5B-Diffusers"),
                    help="local folder: huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir <folder>")
    ap.add_argument("--prompt", default="ocean waves rolling onto a sandy beach at sunset, foam on the sand, gentle camera pan")
    ap.add_argument("--prompts-file", help="one prompt per line (# comments ok); overrides --prompt")
    ap.add_argument("--negative", default=WAN_NEG)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--width", type=int, default=416, help="multiple of 32")
    ap.add_argument("--height", type=int, default=608, help="multiple of 32")
    ap.add_argument("--frames", type=int, default=49, help="4k+1; 49 = 2 s at 24 fps")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--flow-shift", type=float, default=0.0, help="0 = scheduler default (5.0); ComfyUI template used 8")
    ap.add_argument("--dmd-steps", default="", help="few-step DMD sampling with this timestep list instead of the "
                    "UniPC pipeline, e.g. FastWan2.2-TI2V-5B: 1000,757,522 (no CFG; --steps/--cfg/--flow-shift ignored)")
    ap.add_argument("--dmd-shift", type=float, default=8.0, help="DMD sigma-table shift (FastVideo DMD_TRAINING_NOISE_SHIFT)")
    ap.add_argument("--image", default="", help="I2V: animate this image (first frame comes from it). TI2V-5B "
                    "needs --dmd-steps (DMD path only, no --steps/--compare). Single prompt only. The image is "
                    "center-cropped + resized to --width x --height (if the image is portrait and --width/--height "
                    "are still the landscape defaults, they're swapped automatically); works with --enhance.")
    ap.add_argument("--skip", default=DEFAULT_SKIP, help="comma-separated layer patterns kept on the normal path")
    ap.add_argument("--group-blocks", type=int, default=1, help="normal path: transformer blocks per offload group")
    ap.add_argument("--vae-dtype", default="float16", choices=["float32", "float16", "bfloat16"],
                    help="float16 (default): the fp32 decoder + tiles OOM on 4 GB after a denoise")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-int8-attn", action="store_true", help="patched path: keep attention on stock SDPA (Linears stay int8)")
    ap.add_argument("--no-collapse-padding", action="store_true", help="patched path: do not fold the identical umT5 pad "
                    "rows of cross-attention into one key (full 512-key attn2 calls, as before the xattn branch)")
    ap.add_argument("--attn-skip", default="attn2", help="patched path: module patterns whose attention stays on stock "
                    "SDPA ('' = all int8). Default attn2: int8 cross-attention over the 512 umT5 tokens had 11-33%% rel. error "
                    "(self-attn 1-5%%) and caused the horizontal streaks in the waves clip; stock cross costs +0.6 s/step")
    ap.add_argument("--ffn-chunk", type=int, default=2048, help="patched path: token-chunk each block's FFN "
                    "(3072 -> 14336 -> 3072) in slices of this many tokens, adapted after the first call; 0 = off")
    ap.add_argument("--ffn-headroom", type=int, default=300, help="MB kept free when the FFN slice size is tuned")
    ap.add_argument("--compare", action="store_true", help="normal first, then Pascal's Layer, same seed; JSON report")
    ap.add_argument("--normal-only", action="store_true")
    ap.add_argument("--pl-only", action="store_true", help="Pascal's Layer pass only (the default without --compare)")
    ap.add_argument("--out", default="wan_pl.mp4", help="single prompt: output path (_normal.mp4 added for --compare)")
    ap.add_argument("--out-dir", default="", help="prompt set: directory for p01_patched.mp4, p01_normal.mp4, ...")
    ap.add_argument("--embeds-dir", default=os.path.expanduser("~/.cache/pascals-layer/wan-embeds"))
    ap.add_argument("--store-cache", default="", help="int8 store file (default: auto-keyed under "
                    "~/.cache/pascals-layer/stores; built + saved on the first run, loaded after); 'none' = off")
    ap.add_argument("--json", default="", help="timings JSON (default: next to the outputs)")
    ap.add_argument("--vae", default="tiny", choices=["tiny", "light", "full", "int8"],
                    help="tiny: TAEW2.2 decode (~2 s); light: lighttaew2_2 (~2 s, distilled toward the full VAE); "
                    "full: Wan 2.2 VAE for finals (~150 s); int8: the full VAE decoder through Pascal's Layer "
                    "(3x3x3 causal convs as int8 DP4A / fp32 Winograd 2-D convs, see pascals_layer/wan_vae.py)")
    ap.add_argument("--save-frames", default="", help="decode-only: also save the uint8 frames (N,H,W,3) as .npy")
    ap.add_argument("--tiny-vae-path", default="", help="tiny/light weights file (default: ~/.cache/pascals-layer/taehv, "
                    "auto-download)")
    ap.add_argument("--vae-tile", default=DEFAULT_TILE, help="full VAE tile H,W,strideH,strideW in px "
                    "('' = diffusers default 256/192, ~190 s)")
    ap.add_argument("--enhance", type=float, nargs="?", const=1.5, default=0.0, metavar="SCALE",
                    help="ENHANCE: after the draft (DMD models), upscale x SCALE (default 1.5, dims rounded to /32), "
                    "re-noise to --enhance-t and finish with --enhance-steps DMD steps on the same int8 store. --out is "
                    "the enhanced clip; the draft latents go to <out>_draft.latents.pt")
    ap.add_argument("--enhance-from", default="", help="enhance an existing draft .latents.pt (no draft run); "
                    "prompt from --prompt, or from the draft's _timings.json if --prompt is not given")
    ap.add_argument("--enhance-t", type=int, default=522, help="re-noise timestep (DMD scale, sigma ~= t/1000): "
                    "522 = keep the draft's layout, 757 = freer")
    ap.add_argument("--enhance-steps", type=int, default=1, help="DMD steps at the enhanced size")
    ap.add_argument("--enhance-mode", default="pixel", choices=["pixel", "latent"],
                    help="pixel: tiny decode -> bicubic -> re-encode (default); latent: bicubic on the latents")
    ap.add_argument("--enhance-encoder", default="tiny", choices=["tiny", "full"],
                    help="pixel mode's re-encode step: full (default) = real Wan 2.2 VAE encoder, no halo, "
                    "encoder-only on the GPU (see encode_full_video); tiny = TAEW2.2 encoder, faster but leaves a "
                    "thin dark-edge halo on bright edges")
    ap.add_argument("--enhance-tiles", default="auto", help="RxC spatial tiles for the enhance pass, or auto "
                    "(whole frame, 1x2 then 2x2 on CUDA OOM)")
    ap.add_argument("--enhance-headroom", type=int, default=512, help="extra MB kept free when the store re-picks "
                    "resident int8 layers for the enhance pass (OOM guard at ~7.5k tokens)")
    ap.add_argument("--enhance-overlap", type=int, default=6, help="tile overlap in latent pixels (x16 px)")
    ap.add_argument("--decode-only", default="", help="decode a saved .latents.pt to --out and exit")
    ap.add_argument("--draft", nargs="?", const=0.1, type=float, default=None, metavar="THRESHOLD",
                    help="draft mode: reuse the transformer's cached residual on steps where block 0's residual moved "
                         "less than THRESHOLD (relative L1; default 0.1 when given bare; 0 = off). Approximate; "
                         "for proof clips. Per-clip skipped/computed counts are printed and saved in the JSON.")
    ap.add_argument("--draft-warmup", type=int, default=2, help="draft: always compute the first N steps")
    ap.add_argument("--draft-last", type=int, default=1, help="draft: always compute the last N steps")
    ap.add_argument("--draft-max-skips", type=int, default=3, help="draft: max consecutive reused steps per CFG slot "
                    "(0 = unlimited)")
    prompt_given = any(x == "--prompt" or x.startswith("--prompt=") for x in __import__("sys").argv)
    a = ap.parse_args()
    if a.enhance_from and not a.enhance:
        a.enhance = 1.5
    if a.draft_max_skips == 0:
        a.draft_max_skips = None
    if a.decode_only:
        import logging
        logging.basicConfig(level=logging.WARNING, format="%(message)s"); logging.getLogger("pascals_layer").setLevel(logging.INFO)
        from diffusers.video_processor import VideoProcessor
        from diffusers.utils import export_to_video
        t0 = time.perf_counter()
        vae = get_vae(a)
        lat = torch.load(a.decode_only)
        t1 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        video = decode_any(a, vae, lat)
        frames = VideoProcessor(vae_scale_factor=16).postprocess_video(video.float(), output_type="np")[0]
        _sync(); t2 = time.perf_counter()
        export_to_video(frames, a.out, fps=a.fps)
        if a.save_frames:
            import numpy as np
            np.save(a.save_frames, (np.asarray(frames) * 255).round().clip(0, 255).astype(np.uint8))
        rep = {"vae": a.vae, "vae_load_s": round(t1 - t0, 1), "decode_s": round(t2 - t1, 1),
               "peak_vram_decode_mb": round(torch.cuda.max_memory_allocated() / 2**20),
               "nan": bool(torch.isnan(video).any())}
        if VAE_INT8_STATS:
            rep["int8"] = {k: v for k, v in VAE_INT8_STATS["stats"].items() if not isinstance(v, list)}
        print(json.dumps(rep))
        return
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("pascals_layer").setLevel(logging.INFO)
    for v, n in ((a.width, "width"), (a.height, "height")):
        if v % 32:
            raise SystemExit("--%s must be a multiple of 32 (VAE 16x * patch 2x)" % n)
    if (a.frames - 1) % 4:
        raise SystemExit("--frames must be 4k+1")

    if a.enhance and not (a.dmd_steps or a.enhance_from):
        raise SystemExit("--enhance needs a DMD model run (--dmd-steps), or --enhance-from")
    if a.enhance_from:
        if not prompt_given:
            tj = a.enhance_from.replace(".latents.pt", "").replace("_draft", "") + "_timings.json"
            if os.path.exists(tj):
                a.prompt = json.load(open(tj))["settings"]["prompt"]
                print("prompt from", tj)
        ok, why = pascals_layer.support_status(a.device)
        print("Pascal's Layer:", why)
        embeds = encode_prompts(a.model, [a.prompt], a.negative, a.embeds_dir)
        r = run_enhance_from(a, a.prompt, embeds)
        js = a.json or a.out.replace(".mp4", "") + "_timings.json"
        json.dump({"model": a.model, "settings": {k: v for k, v in vars(a).items() if k != "negative"},
                   "enhance_from": r}, open(js, "w"), indent=1, default=str)
        print("wrote", js)
        return
    if a.prompts_file:
        prompts = [l.strip() for l in open(a.prompts_file, encoding="utf-8") if l.strip() and not l.startswith("#")]
    else:
        prompts = [a.prompt]

    img_cond = img_cond_enh = None
    if a.image:
        if not a.dmd_steps:
            raise SystemExit("--image (I2V) needs --dmd-steps (only wired into the DMD path)")
        if a.compare or a.normal_only:
            raise SystemExit("--image (I2V) only supports the patched DMD path (drop --compare/--normal-only)")
        if len(prompts) != 1:
            raise SystemExit("--image (I2V) supports a single prompt only")
        from PIL import Image as _PILImage
        with _PILImage.open(a.image) as _im:
            portrait = _im.height > _im.width
        if portrait and a.width > a.height:          # caller passed landscape dims for a portrait photo: swap
            a.width, a.height = a.height, a.width
            print("I2V: portrait image, using %dx%d (WxH)" % (a.width, a.height))
        img_cond = encode_image_condition(a, fit_image(a.image, a.width, a.height), a.device)
        if a.enhance:
            eh, ew = enhance_dims(a.height, a.width, a.enhance)
            img_cond_enh = encode_image_condition(a, fit_image(a.image, ew, eh), a.device)

    if a.out_dir or len(prompts) > 1:
        od = a.out_dir or "."
        os.makedirs(od, exist_ok=True)
        outs = {p: {m: os.path.join(od, "p%02d_%s.mp4" % (i + 1, m)) for m in ("patched", "normal")}
                for i, p in enumerate(prompts)}
        js = a.json or os.path.join(od, "wan_compare.json")
    else:
        outs = {prompts[0]: {"patched": a.out, "normal": a.out.replace(".mp4", "") + "_normal.mp4"}}
        js = a.json or a.out.replace(".mp4", "") + "_timings.json"

    ok, why = pascals_layer.support_status(a.device)
    print("Pascal's Layer:", why)
    te0 = time.perf_counter()
    embeds = encode_prompts(a.model, prompts, a.negative, a.embeds_dir)
    encode_s = round(time.perf_counter() - te0, 1)

    report = {"model": a.model, "settings": {k: v for k, v in vars(a).items() if k not in ("negative",)},
              "torch": torch.__version__, "text_encode_s": encode_s,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if a.compare or a.normal_only:
        report["normal"] = run_mode(a, "normal", prompts, embeds, outs)
        json.dump(report, open(js, "w"), indent=1)
    if not a.normal_only:
        if not ok:
            raise SystemExit("unsupported GPU; the normal pipeline still works (--normal-only)")
        report["patched"] = run_mode(a, "patched", prompts, embeds, outs, img_cond=img_cond, img_cond_enh=img_cond_enh)
    if "normal" in report and "patched" in report:
        report["speedup_denoise"] = [round(n["denoise_s"] / p["denoise_s"], 2)
                                     for n, p in zip(report["normal"]["runs"], report["patched"]["runs"])]
        print("denoise speed-up (normal / patched):", report["speedup_denoise"])
    json.dump(report, open(js, "w"), indent=1, default=str)
    print("wrote", js)


if __name__ == "__main__":
    main()
