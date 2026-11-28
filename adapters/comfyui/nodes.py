"""ComfyUI adapter for Pascal's Layer. THIN GLUE ONLY: everything ComfyUI-specific lives here, the math lives in the
`pascals_layer` core package (pure PyTorch). This folder imports comfy.* (GPL-3) and is NOT part of the core
distribution / wheel.

Seams handled here (the core has plain-PyTorch defaults for each):
- comfy.patcher_extension APPLY_MODEL wrapper     -> wraps the UNet call in pascals_layer.engine.activate()
- comfy.ops.CastBiasWeightContext / run_every_op  -> plugged into State.cast / State.on_op (offload-aware casts)
- comfy.lora.calculate_weight                     -> Int8Store.build(weight_fn=...) applies the patcher's LoRA patches
- comfy.sd loader hooks + folder_paths            -> remember checkpoint paths for weight_source=auto
- comfy.model_management                          -> unload before building, VRAM release node, Fast Decode
- attention                                       -> transformer_options["optimized_attention_override"]
"""
import os, sys, logging
import torch
import comfy.patcher_extension

try:
    import pascals_layer
except ImportError:   # running from a source checkout: <repo>/adapters/comfyui -> <repo>
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    import pascals_layer
from pascals_layer import engine, attn as pl_attn, store as pl_store, _build

KEY = "pascals_layer"
_plog = logging.getLogger("PascalsLayer")
ATTN_STATS = {"int8": 0, "fallback": 0, "checks": []}


def _comfy_cast(m, x):
    import comfy.ops
    return comfy.ops.CastBiasWeightContext(m, x, dtype=torch.float32, bias_dtype=torch.float32, offloadable=True)


def _comfy_on_op():
    import comfy.ops
    comfy.ops.run_every_op()


def _make_state(**kw):
    st = engine.State(**kw)
    st.cast = _comfy_cast
    st.on_op = _comfy_on_op
    return st


def make_wrapper(st):
    def apply_model_wrapper(executor, *args, **kwargs):
        with engine.activate(st, executor.class_obj.diffusion_model):
            return executor(*args, **kwargs)
    return apply_model_wrapper


def make_attention_override(prev, pv_int8=True, min_tokens=0):
    check_n = int(os.environ.get("PL_ATTN_CHECK", "0"))

    def override(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kw):
        ok = (mask is None and not skip_reshape and not skip_output_reshape and q.is_cuda and q.dim() == 3
              and q.shape[-1] == heads * 64 and k.shape[-1] == q.shape[-1] and v.shape[-1] == q.shape[-1]
              and q.shape[1] >= min_tokens and kw.get("enable_gqa", False) is False)
        st = engine.active_state()
        if ok and st is not None and st.enabled:
            out = pl_attn.dp4a_attention(q, k, v, heads, scale=kw.get("scale"), pv_int8=pv_int8)
            ATTN_STATS["int8"] += 1
            if len(ATTN_STATS["checks"]) < check_n:
                ref = func(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kw)
                ATTN_STATS["checks"].append({"Nq": q.shape[1], "Nk": k.shape[1], "heads": heads,
                    "rel_frob": ((out.float() - ref.float()).norm() / ref.float().norm()).item(),
                    "max_abs": (out.float() - ref.float()).abs().max().item(), "ref_absmax": ref.float().abs().max().item()})
            return out
        ATTN_STATS["fallback"] += 1
        if prev is not None:
            return prev(func, q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kw)
        return func(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kw)
    return override


# ------------------------------------------------------------------ checkpoint paths (weight_source=auto)
_STORES = {}   # (id(BaseModel), patches_uuid, keep, n_convs, source) -> Int8Store  (one kept: host RAM is precious)
_PATHS = {}    # id(BaseModel) -> checkpoint path, filled by the loader hook below


def _ckpt_list():
    try:
        import folder_paths
        return folder_paths.get_filename_list("checkpoints") + folder_paths.get_filename_list("diffusion_models")
    except Exception:
        return []


def _resolve_source(m, weight_source):
    import folder_paths
    if weight_source == "loaded":
        return None
    if weight_source != "auto":
        return folder_paths.get_full_path("checkpoints", weight_source) or folder_paths.get_full_path("diffusion_models", weight_source)
    # auto: only worth it if the UNet weights are stored below 16 bit
    wd = next((p.dtype for p in m.model.diffusion_model.parameters() if p.dim() == 2), None)
    if wd not in (torch.float8_e4m3fn, torch.float8_e5m2):
        return None
    return getattr(m.model, "_pl_source_path", None) or _PATHS.get(id(m.model))


def _hook_loaders():
    """Remember which file each loaded checkpoint/UNet came from (ComfyUI does not keep the path on the model)."""
    import comfy.sd
    if getattr(comfy.sd, "_pl_hooked", False):
        return
    for fn_name in ("load_checkpoint_guess_config", "load_diffusion_model"):
        orig = getattr(comfy.sd, fn_name, None)
        if orig is None:
            continue
        def wrap(*a, _orig=orig, **k):
            out = _orig(*a, **k)
            path = a[0] if a and isinstance(a[0], str) else k.get("ckpt_path") or k.get("unet_path")
            mp = out[0] if isinstance(out, (tuple, list)) else out
            try:
                if path and mp is not None:
                    _PATHS[id(mp.model)] = path
            except Exception:
                pass
            return out
        setattr(comfy.sd, fn_name, wrap)
    comfy.sd._pl_hooked = True
    # ComfyUI-GGUF's UnetLoaderGGUF bypasses load_diffusion_model/load_checkpoint_guess_config (it calls
    # load_diffusion_model_state_dict with an already-parsed sd dict, no path arg) -- hook its own load_unet
    # so GGUF models (e.g. Flux.2 Klein) also get a stable disk-cache identity.
    def _find_gguf_nodes():
        import sys as _sys
        for modname, mod in list(_sys.modules.items()):
            if "GGUF" in modname and mod is not None and hasattr(mod, "UnetLoaderGGUF"):
                return mod
        return None

    def _patch_gguf_nodes(gguf_nodes):
        if gguf_nodes is None or getattr(gguf_nodes, "_pl_gguf_hooked", False):
            return False
        orig_load_unet = gguf_nodes.UnetLoaderGGUF.load_unet
        def wrapped_load_unet(self, unet_name, *a, _orig=orig_load_unet, **k):
            out = _orig(self, unet_name, *a, **k)
            try:
                import folder_paths
                path = folder_paths.get_full_path("unet_gguf", unet_name) or folder_paths.get_full_path("unet", unet_name)
                mp = out[0] if isinstance(out, (tuple, list)) else out
                if path and mp is not None:
                    _PATHS[id(mp.model)] = path
            except Exception:
                pass
            return out
        gguf_nodes.UnetLoaderGGUF.load_unet = wrapped_load_unet
        gguf_nodes._pl_gguf_hooked = True
        return True

    if not _patch_gguf_nodes(_find_gguf_nodes()):
        # ComfyUI-GGUF may not have finished importing yet when PascalsLayer's own custom-node package
        # loads (custom node load order isn't guaranteed alphabetical) -- poll briefly in a background
        # thread; startup takes many seconds, so this reliably lands well before the first prompt.
        import threading, time as _time
        def _retry():
            for _ in range(100):   # up to ~20s
                _time.sleep(0.2)
                if _patch_gguf_nodes(_find_gguf_nodes()):
                    return
        threading.Thread(target=_retry, daemon=True).start()


try:
    _hook_loaders()
except Exception:
    pass


def _lora_weight_fn(patcher):
    """Int8Store weight hook: apply this patcher's LoRA / weight-wrapper patches (ComfyUI keys are diffusion_model.<name>)."""
    import comfy.lora

    def fn(name, kind, w):
        key = "diffusion_model.%s.%s" % (name, kind)
        if key in patcher.patches:
            w = comfy.lora.calculate_weight(patcher.patches[key], w, key)
        if kind == "weight" and getattr(patcher, "weight_wrapper_patches", None) and key in patcher.weight_wrapper_patches:
            for f in patcher.weight_wrapper_patches[key]:
                w = f(w)
        return w
    return fn


def _disk_cache_path(m, weight_source, keep_l, convs_n, source):
    """-> path on $PASCALS_LAYER_CACHE/store/ to persist this store across ComfyUI restarts, or None if the
    checkpoint's identity (path + size + mtime) can't be established (no safe cache key without it)."""
    import hashlib
    ckpt = source or getattr(m.model, "_pl_source_path", None) or _PATHS.get(id(m.model))
    if not ckpt or not os.path.exists(ckpt):
        return None
    st = os.stat(ckpt)
    parts = (ckpt, st.st_size, int(st.st_mtime), pascals_layer.__version__, weight_source,
             tuple(sorted(keep_l)), convs_n)
    h = hashlib.sha1(repr(parts).encode()).hexdigest()[:16]
    d = os.path.join(_build.cache_dir(), "store")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s-%s.pt" % (os.path.basename(ckpt), h))


def _attach_store(m, st, keep_l, headroom_mb, weight_source="auto"):
    import comfy.model_management as mm
    engine.get_ext()
    dm = m.model.diffusion_model
    mods = pl_store.eligible_linears(dm, keep_l)
    convs = pl_store.eligible_convs(dm, keep_l) if st.convs_on else []
    source = _resolve_source(m, weight_source)
    key = (id(m.model), str(m.patches_uuid), tuple(keep_l), len(convs), source)
    S = _STORES.get(key)
    if S is None:
        for k in list(_STORES):
            _STORES.pop(k).release()
        if getattr(m.model, "current_weight_patches_uuid", None) is not None:
            mm.unload_all_models()   # read pristine (un-LoRA'd) weights
        S = pl_store.Int8Store()
        cache_path = _disk_cache_path(m, weight_source, keep_l, len(convs), source)
        loaded = False
        if cache_path and os.path.exists(cache_path):
            try:
                loaded = S.load(cache_path, list(mods) + list(convs))
            except Exception as e:
                _plog.warning("Pascal's Layer: disk store cache %s failed to load (%s); rebuilding", cache_path, e)
                loaded = False
        if not loaded:
            S.build(mods, convs=convs, source=source, weight_fn=_lora_weight_fn(m))
            if cache_path:
                try:
                    S.save(cache_path)
                except Exception as e:
                    _plog.warning("Pascal's Layer: failed to save disk store cache %s (%s)", cache_path, e)
        _STORES[key] = S
    else:
        S.tracing = True; S.g = 0; S.issued = -1
    removed = 0
    for name, mod in mods:
        wk, bk = "diffusion_model.%s.weight" % name, "diffusion_model.%s.bias" % name
        m.add_object_patch(wk, torch.nn.Parameter(torch.empty(0, dtype=mod.weight.dtype), requires_grad=False))
        if mod.bias is not None:
            m.add_object_patch(bk, None)
        m.patches.pop(wk, None); m.patches.pop(bk, None)
        removed += mod.weight.numel() * mod.weight.element_size() + (mod.bias.numel() * mod.bias.element_size() if mod.bias is not None else 0)
    m.size = max(0, m.model_size() - removed)
    st.store = S
    base = {}

    def budget():
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        act = max(0, torch.cuda.max_memory_allocated() - base.get("alloc", torch.cuda.memory_allocated()))
        return max(0, free - act - (headroom_mb << 20))
    st.resident_budget_fn = budget
    orig_begin = S.begin_call

    def begin():
        if S.tracing:
            torch.cuda.reset_peak_memory_stats(); base["alloc"] = torch.cuda.memory_allocated()
        orig_begin()
    S.begin_call = begin
    _plog.info("Pascal's Layer: %d Linear layers on the int8 store (%.0f MB fp8/fp16 weights no longer loaded by ComfyUI)",
               len(mods), removed / 2**20)


def release_all():
    for k in list(_STORES):
        _STORES.pop(k).release()


class PascalsLayer:
    """One node: int8 DP4A Linear + (optional) convs + int8 attention for GTX 10xx / P40 / P102 (sm_61)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "int8_linear": ("BOOLEAN", {"default": True, "tooltip": "attention q/k/v/out, feed-forward, proj on DP4A"}),
            "int8_attention": ("BOOLEAN", {"default": True, "tooltip": "fused DP4A attention: int8 QK^T (K smoothed) + uint8 P x int8 V"}),
            "int8_convs": ("BOOLEAN", {"default": False, "tooltip": "ResBlock / down / upsampler convs on DP4A (more drift)"}),
            "weight_cache": (["auto", "gpu", "cpu", "requant"], {"default": "auto"}),
        }, "optional": {
            "attention_pv": (["int8", "fp32"], {"default": "int8", "tooltip": "fp32 = only QK^T in int8 (more exact, slower)"}),
            "conv_max_pixels": ("INT", {"default": 4096, "min": 0, "max": 1 << 20}),
            "conv_fullres": ("BOOLEAN", {"default": True}),
            "keep_fp32_patterns": ("STRING", {"default": ""}),
            "int8_weights": (["store", "legacy"], {"default": "store", "tooltip": "store = quantize Linear weights to int8 once (LoRAs before this node included) and stream them to the GPU behind compute; legacy = re-quantize from ComfyUI's cast weight every step"}),
            "weight_source": (["auto", "loaded"] + _ckpt_list(), {"default": "auto", "tooltip": "store: where the int8 weights are quantized from. auto = re-read this model's checkpoint file at original precision (fp16) when ComfyUI loaded it as fp8 and the file can be found; loaded = ComfyUI's loaded (maybe fp8) weights; or pick the checkpoint file"}),
            "vram_headroom_mb": ("INT", {"default": 256, "min": 0, "max": 8192, "tooltip": "store: VRAM kept free beyond the measured activation peak when deciding how many int8 layers stay resident"}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/model"
    DESCRIPTION = "Pascal's Layer: runs the SDXL UNet's heavy math as int8 DP4A (Linear, attention, optionally convs) on Pascal GPUs."

    def patch(self, model, enabled=True, int8_linear=True, int8_attention=True, int8_convs=False, weight_cache="auto",
              attention_pv="int8", conv_max_pixels=4096, conv_fullres=True, keep_fp32_patterns="", int8_weights="store",
              vram_headroom_mb=256, weight_source="auto"):
        if enabled and not pascals_layer.is_supported():
            _plog.warning("Pascal's Layer disabled: %s", pascals_layer.support_status()[1])
            return (model,)
        m = model.clone()
        keep = engine.split_patterns(keep_fp32_patterns)
        st = _make_state(enabled=enabled, keep_patterns=keep, cache=weight_cache, min_tokens=128, convs=int8_convs,
                         conv_max_px=conv_max_pixels, conv_fullres=conv_fullres, linear=int8_linear)
        if enabled and int8_linear and int8_weights == "store":
            _attach_store(m, st, keep, vram_headroom_mb, weight_source)
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEY, make_wrapper(st))
        if enabled and int8_attention:
            to = m.model_options.setdefault("transformer_options", {})
            to = dict(to); m.model_options["transformer_options"] = to
            to["optimized_attention_override"] = make_attention_override(to.get("optimized_attention_override"), attention_pv == "int8")
            pl_attn.get_ext()
        if enabled:
            engine.get_ext()
        return (m,)


class PascalsLayerReleaseVRAM:
    """Give Pascal's Layer's GPU memory back after sampling. The int8 store keeps resident layers on the GPU between
    jobs, outside ComfyUI's memory manager (/free can't see it), so the NEXT normal job can OOM in its VAE decode.
    Passes the LATENT through and drops every store's GPU-resident layers; the pinned host copy stays (no rebuild)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)},
                "optional": {"release_host": ("BOOLEAN", {"default": False,
                             "tooltip": "also drop the pinned host int8 store (~1.8 GB RAM); next job rebuilds it (~20 s)"}),
                             "unload_models": ("BOOLEAN", {"default": False,
                             "tooltip": "also unload every model (ComfyUI puts the real weights back in place of Pascal's Layer's empty ones) - use at the end of a job"})}}

    RETURN_TYPES = ("LATENT",)
    OUTPUT_NODE = True   # also runs as a one-node cleanup graph (EmptyLatentImage -> this)
    FUNCTION = "release"
    CATEGORY = "advanced/model"

    def release(self, samples, release_host=False, unload_models=False):
        if unload_models or release_host:
            # a PL-patched model left loaded has EMPTY Linear weights (object patches); a later plain job on the
            # same checkpoint can re-use that load and crash ("mat2 must be a matrix"). Unloading restores them.
            import comfy.model_management as mm
            mm.unload_all_models()
        freed = 0
        for k in list(_STORES):
            if release_host:
                _STORES.pop(k).release()
            else:
                freed += _STORES[k].drop_resident()
        torch.cuda.empty_cache()
        _plog.info("Pascal's Layer: released %.0f MB of GPU-resident int8 layers%s", freed / 2**20,
                   " + host store" if release_host else "")
        return (samples,)


class PascalsLayerFastDecode:
    """Decode with a small VAE (TAESD/TAESDXL) straight on the GPU. Stock VAEDecode budgets ~9 GB for TAESDXL at 1024
    (its memory_used_decode formula), so on a 4 GB card it unloads the whole UNet before every decode and reloads it
    for the next image: ~1.5 s of PCIe traffic around a 0.24 s decode. This node skips that dance; if the decode
    itself runs out of VRAM it frees memory the normal way and retries once."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"

    def decode(self, samples, vae):
        import comfy.model_management as mm
        fsm = vae.first_stage_model
        dev = mm.get_torch_device()
        x = samples["samples"]
        if getattr(x, "is_nested", False):
            x = x.unbind()[0]
        for attempt in range(2):
            try:
                fsm.to(dev)
                with torch.no_grad():
                    out = fsm.decode(x.to(dev, vae.vae_dtype)).float()
                    img = vae.process_output(out).movedim(1, -1).cpu()
                break
            except torch.cuda.OutOfMemoryError:
                if attempt:
                    raise
                mm.free_memory(3 << 30, dev)
        fsm.to(vae.patcher.offload_device)
        return (img,)


NODE_CLASS_MAPPINGS = {
    "PascalsLayer": PascalsLayer,
    "PascalsLayerFastDecode": PascalsLayerFastDecode,
    "PascalsLayerReleaseVRAM": PascalsLayerReleaseVRAM,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PascalsLayer": "Pascal's Layer (DP4A int8 UNet)",
    "PascalsLayerFastDecode": "Pascal's Layer: Fast Decode (TAESD, no UNet unload)",
    "PascalsLayerReleaseVRAM": "Pascal's Layer: Release VRAM (after sampling)",
}
