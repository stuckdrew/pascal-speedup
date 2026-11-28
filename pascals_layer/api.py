"""Public API: patch(model) / release() / is_supported(). Plain PyTorch; works on any nn.Module UNet whose blocks use the
ldm/ComfyUI names (input_blocks / middle_block / output_blocks) or the diffusers names (down_blocks / mid_block /
up_blocks), e.g. diffusers' UNet2DConditionModel for SDXL and SD 1.5."""
import logging, threading
import torch

from . import _build, engine, attn as _attn
from .store import Int8Store, eligible_linears, eligible_convs

log = logging.getLogger("pascals_layer")
_HANDLES = []
_lock = threading.Lock()


def is_supported(device=None):
    """True if `device` (default: current CUDA device) is sm_61 / sm_70. Never raises, never compiles."""
    return _build.is_supported(device)


def support_status(device=None):
    """-> (ok, human-readable reason)."""
    return _build.support_status(device)


class Patch:
    """Handle returned by patch(). Call .release() (or pascals_layer.release()) to restore the model."""

    def __init__(self, model, state, attn_hooked, stashed, wrapper, orig_forward):
        self._ffn_mods = []
        self.ffn_chunk = None
        self.model = model
        self.state = state
        self._attn_hooked = attn_hooked
        self._stashed = stashed          # [(module, weight Parameter, bias Parameter|None, original device)]
        self._wrapper = wrapper
        self._orig_forward = orig_forward
        self.draft = None                # DraftCache handle when patch(draft=...) was used
        self.released = False

    def stats(self):
        st = self.state
        out = {"counts": dict(st.counts), "calls_s": list(st.calls[-8:]), "where": st.where,
               "attention": dict(_attn.ATTN_STATS)}
        if st.store is not None:
            out["store"] = dict(st.store.stats)
            out["store_layers"] = len(st.store.ent)
        if self.ffn_chunk is not None:
            c = self.ffn_chunk
            out["ffn_chunk"] = {"tokens": c.tokens, "calls": c.calls, "oom": c.oom, "tune_log": list(c.log)}
        return out

    def release_vram(self):
        """Drop GPU-resident int8 layers but keep the patch and the pinned host store (no rebuild). The next call
        streams everything, then re-picks residents. -> bytes freed."""
        S, freed = self.state.store, 0
        if S is not None:
            freed = S.drop_resident()
            S.tracing = True; S.g = 0; S.issued = -1   # re-trace on the next call, then re-pick residents
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return freed

    def chunk_ffn(self, tokens=2048, headroom_mb=300, grow=True):
        """Run diffusers-style FeedForward modules (net[0] = GELU with .proj, net[-1] = Linear; both on the int8
        store) over token slices: the expanding K -> I intermediate exists only for one slice at a time (exact
        per-token math; weights fetched once per call). Slice size adapts after the first chunked call to keep
        `headroom_mb` free. -> engine.FFNChunk (tokens, log, oom, calls)."""
        st = self.state
        if st.store is None:
            raise RuntimeError("chunk_ffn needs weights='store'")
        cfg = engine.FFNChunk(tokens, headroom_mb, grow)
        n = 0
        for name, m in self.model.named_modules():
            net = getattr(m, "net", None)
            if not isinstance(net, torch.nn.ModuleList) or len(net) < 2:
                continue
            g, down = net[0], net[-1]
            proj = getattr(g, "proj", None)
            if not (isinstance(proj, torch.nn.Linear) and isinstance(down, torch.nn.Linear)
                    and id(proj) in st.store.ent and id(down) in st.store.ent and hasattr(g, "gelu")):
                continue
            act = g.gelu

            def fwd(x, *a, _p=proj, _d=down, _act=act, _m=m, **k):
                if engine._ACTIVE is st and st.enabled and not a and not k and x.is_cuda:
                    return engine.ffn_chunked(st, _p, _d, _act, x, cfg)
                return type(_m).forward(_m, x, *a, **k)
            m.forward = fwd
            self._ffn_mods.append(m)
            n += 1
        log.info("Pascal's Layer: token-chunked FFN in %d modules (start %d tokens, headroom %d MB)", n, cfg.tokens, headroom_mb)
        self.ffn_chunk = cfg
        return cfg

    def release(self):
        if self.released:
            return
        st, model = self.state, self.model
        st.enabled = False
        for m in self._ffn_mods:
            m.__dict__.pop("forward", None)
        self._ffn_mods = []
        if getattr(self, "draft", None) is not None:
            self.draft.release()
            self.draft = None
        if model.__dict__.get("forward") is self._wrapper:
            if self._orig_forward is None:
                del model.forward
            else:
                model.forward = self._orig_forward
        else:
            log.warning("Pascal's Layer: %s.forward was re-wrapped after patch(); leaving the (now disabled) wrapper "
                        "in place", type(model).__name__)
        for m, w, b, dev in self._stashed:
            m.weight = torch.nn.Parameter(w.data.to(dev), requires_grad=w.requires_grad)
            if b is not None:
                m.bias = torch.nn.Parameter(b.data.to(dev), requires_grad=b.requires_grad)
        self._stashed = []
        st.uninstall()
        if st.store is not None:
            st.store.release()
            st.store = None
        for hk in getattr(self, "_hooks", []):
            hk.remove()
        self._hooks = []
        if self._attn_hooked:
            _attn.unhook_sdpa()
            self._attn_hooked = False
        self.released = True
        with _lock:
            if self in _HANDLES:
                _HANDLES.remove(self)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def patch(model, skip=(), device="cuda", *, linear=True, attention=True, attention_pv="int8", convs=False,
          conv_max_pixels=4096, conv_fullres=True, weights="store", legacy_cache="auto", source=None, weight_fn=None,
          vram_headroom_mb=256, skip_first_blocks=0, skip_last_blocks=0, strict=True, cross_kv=False,
          keep_originals=True, store_cache=None, attention_skip=(), draft=None, collapse_padding=True):
    """Run `model`'s heavy Linear (and optionally Conv2d) layers and its attention as int8 DP4A on `device`.

    collapse_padding: in cross-attention SDPA calls (key count != query count, no mask), fold trailing identical
        key/value rows (zero-padded text contexts, e.g. Wan's 512 umT5 tokens) into one key with a +log(count) logit
        bias and run stock SDPA on the remaining few rows. Exact (same function), 4-16x fewer keys. Works with
        attention=False and inside attention_skip modules too (see attn.collapse_padding).

    model: the denoiser nn.Module (e.g. diffusers `pipe.unet`). Put it on `device` first. Apply / fuse LoRAs BEFORE
        patching (diffusers: pipe.fuse_lora()); the int8 store is a snapshot of the weights at patch time.
    skip: layer-name substrings or globs kept on the normal path, e.g. ["attn1.to_out", "proj_out"].
    attention: route eligible torch.nn.functional.scaled_dot_product_attention calls (head_dim 64 or 128, no mask) made
        inside model.forward to the DP4A attention kernel. attention_pv: "int8" | "fp32" (more exact, slower).
    convs: also run ResBlock / down / upsampler convs on DP4A (more drift; off by default).
    weights: "store" (quantize once, keep int8 in pinned host RAM, stream to the GPU behind compute; the original
        Linear weights move to CPU RAM until release) or "legacy" (quantize from the module weight per call /
        cached on GPU per `legacy_cache`: auto|gpu|cpu|requant).
    source: optional .safetensors file (or list of shards) to quantize the store from (original fp16 weights when the model was loaded
        in a lower precision). weight_fn(name, kind, tensor) -> tensor: optional hook on each weight before quant.
    draft: opt-in draft mode (approximate step-to-step reuse): a threshold float or a dict of draft_cache() kwargs.
        Released with the patch (handle.draft is the DraftCache).
    cross_kv: also put cross-attention to_k / to_v (attn2) on int8. Off for SD/SDXL (77 text tokens, not worth it);
        on for long text contexts such as Wan's 512 umT5 tokens.
    keep_originals: True keeps the original Linear weights in CPU RAM so release() can restore them. False drops
        them (saves a full copy of the weights in RAM, e.g. Wan 5B on a 16 GB box); after release() the model's
        stored Linears are empty placeholders and the model must be reloaded.
    store_cache: optional file path. If it exists and matches the model's stored layers, the int8 store is loaded
        from it (no quantization, and the stored Linears' weights are never read, so they may be meta tensors);
        otherwise the store is built and saved there. The key is the caller's job: include the weights' identity,
        `skip` and `cross_kv` in the file name (a stale file with matching names/shapes is not detected).
    attention_skip: module-name patterns (same syntax as skip) whose SDPA calls stay on stock attention, e.g.
        ["blocks.0.", "blocks.29."] or ["attn2"] (cross-attention). Done with forward pre/post hooks that switch the
        int8 attention off while a matching module runs; no kernel change.
    strict: if the device is unsupported, raise RuntimeError (True) or log and return None (False).
    -> Patch handle (also tracked for pascals_layer.release()).
    """
    if weights not in ("store", "legacy"):
        raise ValueError("weights must be 'store' or 'legacy'")
    ok, why = _build.support_status(device)
    if not ok:
        if strict:
            raise RuntimeError("Pascal's Layer: " + why)
        log.warning("Pascal's Layer not applied: %s", why)
        return None
    dev = torch.device(device)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    with _lock:
        prev = [h for h in _HANDLES if h.model is model]
    for h in prev:
        h.release()

    keep = engine.split_patterns(skip)
    st = engine.State(True, skip_first_blocks, skip_last_blocks, keep, legacy_cache, min_tokens=128, convs=convs,
                      conv_max_px=conv_max_pixels, conv_fullres=conv_fullres, linear=linear, device=dev,
                      cross_kv=cross_kv)
    engine.get_ext(dev)
    stashed = []
    if linear and weights == "store":
        mods = eligible_linears(model, keep, cross_kv=cross_kv)
        if skip_first_blocks or skip_last_blocks:
            log.warning("Pascal's Layer: skip_first/last_blocks only apply to weights='legacy'; use skip=[...] patterns")
        cvs = eligible_convs(model, keep) if convs else []
        S = Int8Store(device=dev)
        if mods:
            import os
            if not (store_cache and os.path.exists(store_cache) and S.load(store_cache, list(mods) + list(cvs))):
                S.build(mods, convs=cvs, source=source, weight_fn=weight_fn)
                if store_cache:
                    S.save(store_cache)
            st.store = S
        for name, m in mods:
            stashed.append((m, m.weight, m.bias, m.weight.device))
            pd = "cpu" if m.weight.is_meta else m.weight.device   # meta skeleton (weights from `source`): real placeholder
            m.weight = torch.nn.Parameter(torch.empty(0, dtype=m.weight.dtype, device=pd), requires_grad=False)
            if m.bias is not None:
                m.bias = None
        if not keep_originals:
            stashed = []   # nothing to restore; the caller reloads the model after release()
        # originals go to CPU RAM (restored on release) so they stop occupying VRAM
        for i, (m, w, b, d) in enumerate(stashed):
            stashed[i] = (m, torch.nn.Parameter(w.data.cpu(), requires_grad=w.requires_grad),
                          torch.nn.Parameter(b.data.cpu(), requires_grad=b.requires_grad) if b is not None else None, d)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base = {}

        def budget():
            free = torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
            act = max(0, torch.cuda.max_memory_allocated(dev) - base.get("alloc", torch.cuda.memory_allocated(dev)))
            return max(0, free - act - (vram_headroom_mb << 20))
        st.resident_budget_fn = budget
        if st.store is not None:
            orig_begin = S.begin_call

            def begin():
                if S.tracing:
                    torch.cuda.reset_peak_memory_stats(dev); base["alloc"] = torch.cuda.memory_allocated(dev)
                orig_begin()
            S.begin_call = begin
        log.info("Pascal's Layer: %d Linear + %d Conv layers on the int8 store", len(mods), len(cvs))

    st.attn_on = bool(attention)
    st.attn_pv_int8 = attention_pv == "int8"
    st.collapse_pad = bool(collapse_padding)
    if attention:
        _attn.get_ext(dev)
    if attention or collapse_padding:
        _attn.hook_sdpa()
    hooks = []
    askip = engine.split_patterns(attention_skip)
    if attention and askip:
        def _off(m, args):
            m._pl_attn_prev = st.attn_on; st.attn_on = False

        def _on(m, args, out):
            st.attn_on = getattr(m, "_pl_attn_prev", True)
        n_as = 0
        for name, m in model.named_modules():
            if name and engine.matches_any(name, askip) and not engine.matches_any(name.rsplit(".", 1)[0], askip):
                hooks += [m.register_forward_pre_hook(_off), m.register_forward_hook(_on)]
                n_as += 1
        log.info("Pascal's Layer: stock attention inside %d modules (%s)", n_as, ",".join(askip))

    orig_forward = model.__dict__.get("forward")

    def forward(*a, **k):
        if not st.enabled:
            return (orig_forward or type(model).forward.__get__(model))(*a, **k)
        with engine.activate(st, model):
            return (orig_forward or type(model).forward.__get__(model))(*a, **k)
    model.forward = forward
    h = Patch(model, st, bool(attention or collapse_padding), stashed, forward, orig_forward)  # hooked iff hook_sdpa() ran
    h._hooks = hooks
    # draft: None/0 = off; a float = draft_cache(model, threshold=draft); a dict = draft_cache(model, **draft).
    # Approximate step-to-step reuse (see draft_cache.py); released together with the patch.
    if draft:
        from .draft_cache import draft_cache as _dc
        h.draft = _dc(model, **(draft if isinstance(draft, dict) else {"threshold": float(draft)}))
    with _lock:
        _HANDLES.append(h)
    return h


def release(handle=None):
    """Release one patch handle, or every active patch (restores weights/forwards, frees the int8 store + VRAM)."""
    if handle is not None:
        handle.release()
        return
    with _lock:
        hs = list(_HANDLES)
    for h in hs:
        h.release()
