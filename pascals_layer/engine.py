"""DP4A int8 Linear / Conv2d engine for Pascal (sm_61) and Volta (sm_70). Pure PyTorch + the JIT-built CUDA kernels.

How it works:
- `activate(state, root)` turns a global "active" state on only while that model's forward runs. Linear / Conv2d
  modules get an instance-level forward that checks the state; when inactive (other models, patch released) it
  calls the stock forward.
- Eligible Linear layers: in_features % 64 == 0, out_features % 128 == 0, inside a UNet block, and M (tokens) a
  multiple of 128 or paddable with <= 12.5% waste (legacy path). Cross-attn to_k/to_v (M=77), time/label
  embeddings etc. fall back to the stock path.
- Weights: per-output-channel symmetric int8. Either quantized once into the int8 store (store.py, default) or,
  on the legacy path, quantized from the module's weight and cached (GPU if VRAM allows, else 'requant' every call).
- Activations: per-token dynamic int8 (fused kernel). Accumulate int32, scale in fp32.

Host-framework seams are optional hooks on the state, defaulting to plain PyTorch:
- state.cast(module, x) -> context manager yielding (weight_fp32, bias_fp32 | None) on x.device
  (a host that offloads/casts weights itself, e.g. ComfyUI, plugs its own cast here)
- state.on_op() called before every int8 op (a host's interrupt / per-op hook), default None
"""
import os, re, time, fnmatch, logging, contextlib
import torch

from . import _build

log = logging.getLogger("pascals_layer")
_ext = None

# Layers inside these blocks are candidates. Recognised names (matched at the start of the module name):
#   original / ComfyUI (ldm) UNet:  input_blocks.N.  middle_block.  output_blocks.N.
#   diffusers UNet:                 down_blocks.N.   mid_block.     up_blocks.N.
#   diffusers DiT (Wan 2.x):        blocks.N.   (top-level only: SDXL's nested transformer_blocks never start a name)
#   Flux / Flux.2 (klein) DiT:      double_blocks.N.  single_blocks.N.  (the ComfyUI Flux model class; img/txt joint
#                                   attention qkv/proj + img_mlp/txt_mlp in double blocks, linear1/linear2 in single)
BLOCK_RE = re.compile(r"((?:input|output|down|up|double|single)_blocks\.\d+|middle_block|mid_block|blocks\.\d+)\.")
# conv_in / conv_out stay fp32 (ldm names; diffusers' conv_in/conv_out are outside the blocks anyway)
FP32_CONVS = ("input_blocks.0.0", "out.2", "conv_in", "conv_out")
CROSS_KV_RE = re.compile(r"attn2\.to_[kv]$")   # M = 77 text tokens (SD/SDXL cross-attn): stays on the stock path;
# Flux/Flux.2's img_attn/txt_attn are joint self-attention (no short fixed-M cross-attn), so this never matches there.

PROFILE = os.environ.get("PASCALS_LAYER_PROFILE", "") not in ("", "0")
STATS = os.environ.get("PASCALS_LAYER_STATS", "") not in ("", "0")
# gemm-opt (W8A8 Linear pass: quant_pad, activation-quant reuse, fused tanh-GELU epilogue + row max; kernel_src.py) is
# ON by default (end-to-end GPU check passed 2026-10-26, ~5% faster): PL_GEMM_OPT=0 opts out to the GPU-proven path
# (kernel_src_proven.py = the wan-chunk/standalone GEMM source, pad + quant + gemm2). Read once at import.
GEMM_OPT = os.environ.get("PL_GEMM_OPT", "1") not in ("", "0")
# gemm-opt sub-switches (A/B on the GPU, only while gemm-opt is on): PL_FUSE_GELU=0 -> no tanh-GELU epilogue / row-max;
# PL_REUSE_QUANT=0 -> quantize every call even when consecutive Linears share one input tensor (attn to_q/to_k/to_v).
FUSE_GELU = GEMM_OPT and os.environ.get("PL_FUSE_GELU", "1") != "0"
REUSE_QUANT = GEMM_OPT and os.environ.get("PL_REUSE_QUANT", "1") != "0"
REUSE_MAX_BYTES = 64 << 20   # don't pin bigger activations in the reuse cache (the Wan ffn intermediate is 190 MB)


def get_ext(device=None):
    global _ext
    if _ext is None:
        if GEMM_OPT:
            from .kernel_src import CUDA_SRC, CPP_SRC
            _ext = _build.build("pascals_layer_gemm_opt", CPP_SRC, CUDA_SRC,
                                ["gemm", "gemm2", "gemm2e", "quant", "quant_pad", "im2col_quant", "conv1s"],
                                "build_gemm_opt", device)
        else:
            from .kernel_src_proven import CUDA_SRC, CPP_SRC
            _ext = _build.build("pascals_layer_gemm", CPP_SRC, CUDA_SRC, ["gemm", "gemm2", "quant", "im2col_quant", "conv1s"],
                                "build_gemm", device)
    return _ext


def matches_any(name, patterns):
    return any(fnmatch.fnmatch(name, p) if any(c in p for c in "*?[") else p in name for p in patterns)


def split_patterns(s):
    if s is None:
        return []
    if isinstance(s, str):
        return [p.strip() for p in re.split(r"[,\n]", s) if p.strip()]
    return [p.strip() for p in s if p and p.strip()]


@contextlib.contextmanager
def plain_cast(m, x):
    """Default weight cast: the module's own weight/bias as fp32 on the activation's device."""
    w = m.weight.to(x.device, torch.float32)
    b = m.bias.to(x.device, torch.float32) if m.bias is not None else None
    yield w, b


# ---------------------------------------------------------------- state
_ACTIVE = None          # State while a patched model is running


def active_state():
    return _ACTIVE


class State:
    def __init__(self, enabled=True, skip_first=0, skip_last=0, keep_patterns=(), cache="auto", min_tokens=128,
                 convs=False, conv_max_px=4096, conv_fullres=True, linear=True, device="cuda", cross_kv=False):
        self.enabled = enabled
        self.cross_kv = cross_kv   # True: attn2.to_k/to_v also on int8 (long text context, e.g. Wan's 512 tokens)
        self.skip_first, self.skip_last = skip_first, skip_last
        self.keep = split_patterns(keep_patterns)
        self.cache_mode = cache
        self.min_tokens = min_tokens
        self.device = torch.device(device)
        self.layers = {}      # id(module) -> name (eligible by name/shape config)
        self.wcache = {}      # id(module) -> (wq, ws, bias_f32)
        self.where = None     # "gpu" | "cpu" | "requant"
        self.counts = {"dp4a": 0, "fallback": 0}
        self.calls = []       # per-call seconds (last 64)
        self.prepared_for = None
        self.linear_on = linear
        self.convs_on = convs
        self.conv_fullres = conv_fullres
        self.conv_max_px = conv_max_px   # 3x3: int8 only if Ho*Wo <= this (per sample); 1x1: <= this/4
        self.convs = {}       # id(module) -> name
        self.profile = PROFILE
        self.ev = {"conv": [], "linear": []}
        self.prof = []
        self.store = None          # store.Int8Store: int8 weights built once, streamed per call
        self.resident_budget = 0
        self.resident_budget_fn = None
        self.installed = []        # modules whose forward we replaced
        # host seams (see module docstring)
        self.cast = plain_cast
        self.on_op = None
        # gemm-opt: activation-quant reuse + fused-epilogue hand-off (see _quant_act / _gelu_fused_forward)
        self.fuse_gelu, self.reuse_quant = FUSE_GELU, REUSE_QUANT
        self.actq = None       # (key, ref, xq, xs): last quantized activation; ref pins its storage
        self.prequant = None   # (key, ref, rmax): output of a fused GEMM whose per-row absmax is already known
        self.epi_want = None   # set by a fused activation wrapper around its Linear call
        self.epi_done = False

    def _op(self):
        if self.on_op is not None:
            self.on_op()

    def prepare(self, dm):
        if self.prepared_for is dm:
            return
        self.layers.clear(); self.wcache.clear()
        cand = []
        for name, m in dm.named_modules():
            if isinstance(m, torch.nn.Linear):
                install(m, self)
                if m.in_features % 64 == 0 and m.out_features % 128 == 0:
                    cand.append((name, m))
            elif self.fuse_gelu and is_fusable_gelu(m):
                install_gelu(m, self)
        # block order for skip_first/skip_last: unique block prefixes in module order
        order = []
        for name, _ in cand:
            mt = BLOCK_RE.match(name)
            if mt and mt.group(1) not in order:
                order.append(mt.group(1))
        skip = set(order[:self.skip_first]) | set(order[len(order) - self.skip_last:] if self.skip_last else [])
        need = 0
        self.convs.clear()
        for name, m in dm.named_modules():
            if isinstance(m, torch.nn.Conv2d):
                install_conv(m, self)
                k = m.kernel_size
                if not (self.convs_on and k in ((1, 1), (3, 3)) and m.groups == 1 and m.dilation == (1, 1)
                        and m.padding == (k[0] // 2, k[1] // 2) and m.padding_mode == "zeros" and m.stride in ((1, 1), (2, 2))
                        and m.in_channels % 64 == 0):
                    continue
                if name in FP32_CONVS:
                    continue
                mt = BLOCK_RE.match(name)
                if not mt or mt.group(1) in skip:
                    continue
                if matches_any(name, self.keep):
                    continue
                self.convs[id(m)] = name
                need += m.weight.numel()
        for name, m in cand:
            if not self.linear_on:
                break
            mt = BLOCK_RE.match(name)
            if not mt or mt.group(1) in skip:
                continue
            if matches_any(name, self.keep):
                continue
            if CROSS_KV_RE.search(name) and not self.cross_kv:
                continue
            if self.store is not None and id(m) in self.store.ent:
                continue
            self.layers[id(m)] = name
            need += m.in_features * m.out_features
        mode = self.cache_mode
        if mode == "auto":
            free, _ = torch.cuda.mem_get_info(self.device)
            mode = "gpu" if free > need + (1536 << 20) else "requant"
        self.where = mode
        self.prepared_for = dm
        log.info("Pascal's Layer: %d Linear (legacy path) + %d Conv layers on int8 (%.0f MB int8 weights), "
                 "%d blocks skipped, weights: %s", len(self.layers), len(self.convs), need / 2**20, len(skip), mode)

    def uninstall(self):
        for m in self.installed:
            m.__dict__.pop("forward", None)
        self.installed = []
        self.layers.clear(); self.wcache.clear(); self.convs.clear()
        self.prepared_for = None


def _qlinear(w):
    return get_ext().quant(w.contiguous())


def _qconv(w):
    N, C, KH, KW = w.shape
    w2 = w.permute(0, 2, 3, 1).reshape(N, KH * KW * C)
    Np = (N + 127) // 128 * 128
    if Np != N:
        w2 = torch.nn.functional.pad(w2, (0, 0, 0, Np - N))
    return get_ext().quant(w2.contiguous())


def _weights(st, m, x, qfn=_qlinear):
    """int8 weight + per-row scale + fp32 bias on x.device."""
    ent = st.wcache.get(id(m))
    if ent is not None:
        wq, ws, b = ent
        if wq.device != x.device:
            wq = wq.to(x.device, non_blocking=True); ws = ws.to(x.device, non_blocking=True)
            b = b.to(x.device, non_blocking=True) if b is not None else None
        return wq, ws, b
    with st.cast(m, x) as (w, b):
        wq, ws = qfn(w)
        b = b.contiguous() if b is not None else None
        if st.where in ("gpu", "cpu"):
            if st.where == "gpu":
                st.wcache[id(m)] = (wq, ws, b.clone() if b is not None else None)
            else:
                st.wcache[id(m)] = (wq.cpu().pin_memory(), ws.cpu().pin_memory(),
                                    b.cpu().pin_memory() if b is not None else None)
        return wq, ws, b


def is_fusable_gelu(m):
    """diffusers' GELU(proj -> gelu(approximate="tanh")) module (Wan ffn.net.0): the GELU moves into the GEMM epilogue."""
    return (type(m).__name__ == "GELU" and getattr(m, "approximate", None) == "tanh"
            and isinstance(getattr(m, "proj", None), torch.nn.Linear) and callable(getattr(m, "gelu", None)))


def _gelu_fused_forward(self, hidden_states, *args, **kwargs):
    st = _ACTIVE
    if st is None or not st.enabled or not st.fuse_gelu or args or kwargs:
        return type(self).forward(self, hidden_states, *args, **kwargs)
    st.epi_want, st.epi_done = "gelu_tanh", False
    try:
        y = self.proj(hidden_states)
    finally:
        st.epi_want = None
    if not st.epi_done:          # proj went down the stock path: apply the activation as usual
        y = self.gelu(y)
    return y


def _ver(x):
    # inference-mode tensors (diffusers pipelines run under torch.inference_mode) have no version counter and raise
    # on ._version; they get a constant, so an in-place edit between two consumers is not detected for them
    return -1 if x.is_inference() else x._version


def _act_key(x):
    return (x.data_ptr(), x.shape[0], x.shape[1], x.dtype, _ver(x))


def _quant_act(st, ext, x, Mp):
    """Per-token int8 of x [M, K] -> (xq [Mp, K], xs [Mp]); rows M..Mp-1 are zero (no fp pad copy).
    Reused when the same tensor feeds consecutive Linears (attn to_q/to_k/to_v); read once when a fused epilogue
    left the row absmax behind (prequant). Cached entries hold a reference to the source tensor, so its storage
    cannot be recycled under the key; in-place edits bump _version and miss.
    With PL_GEMM_OPT=0: the GPU-proven path (fp pad copy + quant), no reuse."""
    if not GEMM_OPT:
        M = x.shape[0]
        if Mp != M:
            x = torch.nn.functional.pad(x, (0, 0, 0, Mp - M))
        return ext.quant(x)
    key = _act_key(x)
    c = st.actq
    if c is not None and c[0] == key and c[2].shape[0] == Mp:
        st.counts["quant_reuse"] = st.counts.get("quant_reuse", 0) + 1
        return c[2], c[3]
    rmax = None
    pre = st.prequant
    if pre is not None:
        if pre[0] == key:
            rmax = pre[2]
            st.counts["quant_pre"] = st.counts.get("quant_pre", 0) + 1
        st.prequant = None
    xq, xs = ext.quant_pad(x, Mp, rmax)
    if st.reuse_quant and x.numel() * x.element_size() <= REUSE_MAX_BYTES:
        st.actq = (key, x, xq, xs)
    else:
        st.actq = None
    return xq, xs


def _gemm_epi(st, ext, xq, wq, xs, ws, b, half, M):
    """gemm2 + optional fused epilogue requested by the wrapper around this Linear (tanh-GELU, row absmax)."""
    if st.epi_want == "gelu_tanh":
        rmax = torch.zeros(xq.shape[0], device=xq.device, dtype=torch.float32)
        y = ext.gemm2e(xq, wq, xs, ws, b, half, 1, rmax)
        st.epi_done = True
        st.counts["gelu_fused"] = st.counts.get("gelu_fused", 0) + 1
        # the consumer sees y[:M] (same storage, same version counter): hand it the row max
        st.prequant = ((y.data_ptr(), M, y.shape[1], y.dtype, _ver(y)), y, rmax)
        return y
    return ext.gemm2(xq, wq, xs, ws, b, half)


def _store_forward(st, self, input):
    """Store path: weight is a placeholder, always run on DP4A (pad M to 128)."""
    st._op()
    ext = get_ext()
    K = input.shape[-1]
    M = input.numel() // K
    Mp = (M + 127) // 128 * 128
    x = input.reshape(M, K)
    if x.dtype not in (torch.float16, torch.float32):
        x = x.float()
    x = x.contiguous()
    if st.profile:
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
    xq, xs = _quant_act(st, ext, x, Mp)
    wq, ws, b, slot = st.store.get(self)
    y = _gemm_epi(st, ext, xq, wq, xs, ws, b, x.dtype == torch.float16, M)
    st.store.done(slot)
    if st.profile:
        e1 = torch.cuda.Event(enable_timing=True); e1.record(); st.ev["linear"].append((e0, e1))
    if Mp != M:
        y = y[:M]
    st.counts["dp4a"] += 1
    return y.view(*input.shape[:-1], y.shape[-1]).to(input.dtype)


def _patched_forward(self, input, *args, **kwargs):
    st = _ACTIVE
    if st is not None and st.store is not None and id(self) in st.store.ent:
        if not st.enabled or args or kwargs or not input.is_cuda:
            raise RuntimeError("Pascal's Layer: stored int8 layer called outside the patched model run")
        return _store_forward(st, self, input)
    if st is None or not st.enabled or args or kwargs or id(self) not in st.layers or not input.is_cuda:
        if st is not None and st.enabled and id(self) in st.layers:
            st.counts["fallback"] += 1
        return type(self).forward(self, input, *args, **kwargs)
    K = input.shape[-1]
    M = input.numel() // K
    Mp = (M + 127) // 128 * 128
    if M < st.min_tokens or (Mp - M) * 8 > M:
        st.counts["fallback"] += 1
        return type(self).forward(self, input, *args, **kwargs)
    st._op()
    ext = get_ext()
    x = input.reshape(M, K)
    if x.dtype not in (torch.float16, torch.float32):
        x = x.float()
    x = x.contiguous()
    if st.profile:
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
    wq, ws, b = _weights(st, self, x)
    xq, xs = _quant_act(st, ext, x, Mp)
    y = _gemm_epi(st, ext, xq, wq, xs, ws, b, x.dtype == torch.float16, M)
    if st.profile:
        e1 = torch.cuda.Event(enable_timing=True); e1.record(); st.ev["linear"].append((e0, e1))
    if Mp != M:
        y = y[:M]
    st.counts["dp4a"] += 1
    return y.view(*input.shape[:-1], self.out_features).to(input.dtype)


def _conv_patched_forward(self, input, *args, **kwargs):
    st = _ACTIVE
    if st is None or not st.enabled or not st.profile and not st.convs_on:
        return type(self).forward(self, input, *args, **kwargs)
    if st.profile:
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
    y = _conv_int8(st, self, input) if (not args and not kwargs and id(self) in st.convs) else None
    if y is None:
        y = type(self).forward(self, input, *args, **kwargs)
    if st.profile:
        e1 = torch.cuda.Event(enable_timing=True); e1.record(); st.ev["conv"].append((e0, e1))
    return y


def _conv_int8(st, m, x, chunk_bytes=64 << 20):
    """im2col (per-row int8 quant, fused gather) + DP4A GEMM. None -> caller uses the stock path."""
    if x.dim() != 4 or not x.is_cuda:
        return None
    B, C, H, W = x.shape
    k, s, p = m.kernel_size[0], m.stride[0], m.padding[0]
    Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    if Ho * Wo > (st.conv_max_px if k == 3 else st.conv_max_px // 4):
        if k == 3 and st.conv_fullres:
            return _conv_int8_chan(st, m, x)
        st.counts["fallback"] += 1
        return None
    st._op()
    ext = get_ext()
    xd = x if x.dtype in (torch.float16, torch.float32) else x.float()
    xn = xd.permute(0, 2, 3, 1).contiguous()
    slot = None
    if st.store is not None and id(m) in st.store.ent:
        wq, ws, b, slot = st.store.get(m)
    else:
        wq, ws, b = _weights(st, m, xn, _qconv)
    M, K, N = B * Ho * Wo, k * k * C, m.out_channels
    rows = max(128, chunk_bytes // K // 128 * 128)
    half = xd.dtype == torch.float16
    if M <= rows:
        aq, as_ = ext.im2col_quant(xn, 0, (M + 127) // 128 * 128, k, k, s, p)
        y = ext.gemm2(aq, wq, as_, ws, b, half)[:M]
    else:
        y = torch.empty(M, wq.shape[0], device=x.device, dtype=xd.dtype)
        for m0 in range(0, M, rows):
            R = min(rows, (M - m0 + 127) // 128 * 128)
            aq, as_ = ext.im2col_quant(xn, m0, R, k, k, s, p)
            yc = ext.gemm2(aq, wq, as_, ws, b, half)
            y[m0:m0 + R] = yc[:min(R, M - m0)]
    if st.store is not None:
        st.store.done(slot)
    st.counts["conv8"] = st.counts.get("conv8", 0) + 1
    return y[:, :N].view(B, Ho, Wo, N).permute(0, 3, 1, 2).contiguous().to(x.dtype)


def _conv_int8_chan(st, m, x):
    """Full-resolution 3x3 convs: implicit-GEMM DP4A kernel (no im2col buffer). Activations are quantized with one
    scale per input channel; that scale is folded into the weight before its per-output-channel quantization
    (y = sum_c (W[n,:,c]*s_c) * xq[c]), so the kernel accumulates int32 over all taps with no per-tap rescale."""
    st._op()
    ext = get_ext()
    B, C, H, W = x.shape
    xd = x if x.dtype in (torch.float16, torch.float32) else x.float()
    sc = xd.abs().amax(dim=(0, 2, 3)).float().clamp_min(1e-8) / 127.0
    xq = (xd.permute(0, 2, 3, 1).float() / sc).round_().clamp_(-127, 127).to(torch.int8).contiguous()
    with st.cast(m, xd) as (w, b):
        N = w.shape[0]
        w2 = (w.permute(0, 2, 3, 1) * sc).reshape(N, -1)
        Np = (N + 127) // 128 * 128
        if Np != N:
            w2 = torch.nn.functional.pad(w2, (0, 0, 0, Np - N))
        wq, ws = ext.quant(w2.contiguous())
        b = b.contiguous() if b is not None else None
        one = torch.ones(1, device=x.device, dtype=torch.float32)
        y = ext.conv1s(xq, one, wq, ws, b, N, 3, 3, m.stride[0], m.padding[0], False)
    st.counts["conv8f"] = st.counts.get("conv8f", 0) + 1
    return y.to(x.dtype)


def install_conv(m, st=None):
    if "forward" not in m.__dict__:
        m.forward = _conv_patched_forward.__get__(m, type(m))
        if st is not None:
            st.installed.append(m)


def install(m, st=None):
    if "forward" not in m.__dict__:
        m.forward = _patched_forward.__get__(m, type(m))
        if st is not None:
            st.installed.append(m)


def install_gelu(m, st=None):
    if "forward" not in m.__dict__:
        m.forward = _gelu_fused_forward.__get__(m, type(m))
        if st is not None:
            st.installed.append(m)


@contextlib.contextmanager
def activate(st, root):
    """Run `root`'s forward with Pascal's Layer active: prepares layers on first use, streams the int8 store,
    records timing. Hosts wrap their model call in this (core patch() does it via a forward wrapper)."""
    global _ACTIVE
    st.prepare(root)
    prev = _ACTIVE
    _ACTIVE = st
    torch.cuda.synchronize(st.device); t0 = time.perf_counter()
    if st.store is not None:
        st.store.begin_call()
    try:
        yield st
    finally:
        try:
            st.actq = st.prequant = None; st.epi_want = None
            if st.store is not None:
                st.store.end_call(st.resident_budget_fn() if callable(st.resident_budget_fn) else st.resident_budget)
            torch.cuda.synchronize(st.device)
            st.calls.append(time.perf_counter() - t0)
            del st.calls[:-64]
            if st.profile:
                st.prof.append({k: round(sum(a.elapsed_time(b) for a, b in v), 1) for k, v in st.ev.items()} | {"n_conv": len(st.ev["conv"])})
                st.ev = {"conv": [], "linear": []}
        finally:
            _ACTIVE = prev
        if STATS:
            try:
                write_stats(st)
            except Exception:
                pass


def write_stats(st, tag=""):
    """Opt-in (env PASCALS_LAYER_STATS=1): one JSON line per call in <cache>/stats.jsonl."""
    import json
    d = _build.cache_dir()
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "stats.jsonl"), "a") as f:
        f.write(json.dumps({"t": time.time(), "state": id(st), "enabled": st.enabled, "sec": st.calls[-1] if st.calls else None,
                            "counts": dict(st.counts), "where": st.where,
                            "store": dict(st.store.stats) if st.store is not None else None,
                            "layers": len(st.layers), "convs": len(st.convs), "tag": tag,
                            "prof_ms": st.prof[-1] if st.profile and st.prof else None}) + "\n")


# ---------------------------------------------------------------- token-chunked FFN (store path)
class FFNChunk:
    """Adaptive token-slice size for `ffn_chunked`. Starts at `tokens`; after the first chunked FFN the slice is
    re-sized from the measured per-slice VRAM growth so the FFN keeps `headroom_mb` free. Shrinks (halves) on OOM."""

    def __init__(self, tokens=2048, headroom_mb=300, grow=True):
        self.tokens = max(128, tokens // 128 * 128)
        self.headroom = headroom_mb << 20
        self.grow = grow
        self.tuned = False
        self.log = []          # (M, tokens_before, free_mb, extra_mb, tokens_after)
        self.oom = 0
        self.peak_hint = 0     # max_memory_allocated seen around the in-slice reset (adapters: max() with torch's)
        self.calls = 0

    def tune(self, M, free_bytes, extra_bytes):
        """extra_bytes = peak growth of one slice of self.tokens rows; free_bytes = reusable VRAM before it."""
        if extra_bytes <= 0:
            self.tuned = True
            return
        want = int(self.tokens * (free_bytes - self.headroom) / extra_bytes)
        want = max(128, min(want // 128 * 128, (M + 127) // 128 * 128))
        if not self.grow:
            want = min(want, self.tokens)
        self.log.append((M, self.tokens, free_bytes >> 20, extra_bytes >> 20, want))
        self.tokens = want
        self.tuned = True


def _free_vram(dev):
    free = torch.cuda.mem_get_info(dev)[0]
    return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)


def ffn_chunked(st, proj, down, act, x, cfg):
    """FeedForward(x) = down(act(proj(x))) over token slices (exact per-token math), both Linears on the int8
    store. The two int8 weights are fetched ONCE per FFN call (not once per slice), so PCIe traffic is unchanged.
    act: callable applied in place-ish on each slice (sub-sliced so its temporary stays small)."""
    st._op()
    ext = get_ext()
    S = st.store
    K = x.shape[-1]
    M = x.numel() // K
    x2 = x.reshape(M, K)
    if x2.dtype not in (torch.float16, torch.float32):
        x2 = x2.float()
    half = x2.dtype == torch.float16
    wq1, ws1, b1, s1 = S.get(proj)
    wq2, ws2, b2, s2 = S.get(down)
    N = wq2.shape[0]
    out = torch.empty(M, N, dtype=x2.dtype, device=x2.device)
    dev = x2.device
    i = 0
    while i < M:
        c = min(cfg.tokens, M - i)
        measure = not cfg.tuned
        if measure:
            torch.cuda.synchronize(dev)
            free0 = _free_vram(dev)
            cfg.peak_hint = max(cfg.peak_hint, torch.cuda.max_memory_allocated(dev))
            torch.cuda.reset_peak_memory_stats(dev)
            alloc0 = torch.cuda.memory_allocated(dev)
        try:
            cp = (c + 127) // 128 * 128
            xs = x2[i:i + c]
            if cp != c:
                xs = torch.nn.functional.pad(xs, (0, 0, 0, cp - c))
            xq, xsc = ext.quant(xs.contiguous())
            h = ext.gemm2(xq, wq1, xsc, ws1, b1, half)
            del xq, xsc, xs
            for r in range(0, cp, 256):           # activation in small row slices: temp stays ~ 256 x I x 4 B
                h[r:r + 256] = act(h[r:r + 256])
            hq, hsc = ext.quant(h)
            del h
            y = ext.gemm2(hq, wq2, hsc, ws2, b2, half)
            del hq, hsc
            out[i:i + c] = y[:c]
            del y
            st.counts["dp4a"] += 2
        except torch.OutOfMemoryError:
            if cfg.tokens <= 128:
                raise
            cfg.oom += 1
            cfg.tokens = max(128, cfg.tokens // 2 // 128 * 128)
            cfg.tuned = True
            torch.cuda.empty_cache()
            log.warning("Pascal's Layer: chunked FFN OOM at %d tokens, now %d", c, cfg.tokens)
            continue
        if measure:
            torch.cuda.synchronize(dev)
            extra = torch.cuda.max_memory_allocated(dev) - alloc0
            cfg.peak_hint = max(cfg.peak_hint, torch.cuda.max_memory_allocated(dev))
            cfg.tune(M, free0, extra)
            log.info("Pascal's Layer: FFN chunk tuned: M=%d, %d-token slice grew %.0f MB with %.0f MB free -> %d tokens",
                     M, c, extra / 2**20, free0 / 2**20, cfg.tokens)
        i += c
    S.done(s1); S.done(s2)
    cfg.calls += 1
    return out.view(*x.shape[:-1], N).to(x.dtype)
