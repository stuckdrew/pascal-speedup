"""Python side of the int8 DP4A attention: quantize/pad Q, K (smoothed), V (transposed) and call the fused kernel."""
import os, logging
import torch

from . import _build, engine

log = logging.getLogger("pascals_layer")
_ext = None
LOG2E = 1.4426950408889634
DEFAULT_ROWS = int(os.environ.get("PL_ATTN_ROWS", "0"))   # 2 = v2 kernel (swizzled + double-buffered), 3 = v3, 4/8 = v1
DEFAULT_ROWS_128 = int(os.environ.get("PL_ATTN_ROWS_128", "2"))   # head_dim 128: 2 = 4 rows x 256 threads (faster), 3 = 8 rows x 128
# attn-opt (D=128 round 1+2 kernel changes in attn_src.py, strided [B, H, N, D] inputs without transpose copies, the
# per-call non-finite input check) is ON by default (end-to-end GPU check passed 2026-10-26, ~5% faster): PL_ATTN_OPT=0
# opts out to the GPU-proven kernels (attn_src_proven.py) and _dp4a_attention_proven. Read once at import.
ATTN_OPT = os.environ.get("PL_ATTN_OPT", "1") not in ("", "0")


def get_ext(device=None):
    global _ext
    if _ext is None:
        if ATTN_OPT:
            from .attn_src import ATTN_CUDA, ATTN_CPP
            _ext = _build.build("pascals_layer_attn_opt", ATTN_CPP, ATTN_CUDA, ["attn", "quant_heads", "quant_vt"],
                                "build_attn_opt", device)
        else:
            from .attn_src_proven import ATTN_CUDA, ATTN_CPP
            _ext = _build.build("pascals_layer_attn", ATTN_CPP, ATTN_CUDA, ["attn", "quant_heads", "quant_vt"], "build_attn", device)
    return _ext


SUPPORTED_D = (64, 128)


def _pad_to(n, m=64):
    return (n + m - 1) // m * m


def _q_rows(x, extra_scale, Np):
    """x [BH, N, D] fp32 -> int8 [BH, Np, D], scale [BH, Np] (per token+head)."""
    BH, N, D = x.shape
    s = x.abs().amax(-1).clamp_min_(1e-8) / 127.0
    q = torch.zeros(BH, Np, D, device=x.device, dtype=torch.int8)
    q[:, :N] = (x / s[..., None]).round_().clamp_(-127, 127).to(torch.int8)
    sp = torch.zeros(BH, Np, device=x.device, dtype=torch.float32)
    sp[:, :N] = s * extra_scale
    return q, sp


def dp4a_attention(q, k, v, heads, scale=None, pv_int8=True, smooth_k=True, rows=None, fused_prep=True):
    """q [B, Nq, H*D], k/v [B, Nk, H*D] (any float dtype, CUDA) -> [B, Nq, H*D] in q.dtype. No mask, head_dim D in SUPPORTED_D.
    D=128: int8 PV only (pv_int8 must be True); rows 3 = 8 query rows/thread on 128 threads, 2 = 4 rows on 256.
    Also accepts q/k/v as [B, H, N, D] (the SDPA layout; any strides): the fused prep reads it in place, no transpose copy
    (default; with PL_ATTN_OPT=0 transposed to [B, N, H*D] and run on the proven path, as the proven hook did)."""
    bhnd = q.dim() == 4
    if not ATTN_OPT:
        if bhnd:
            B, H, Nq, D = q.shape
            q, k, v = (x.transpose(1, 2).reshape(B, x.shape[2], H * D) for x in (q, k, v))
        out = _dp4a_attention_proven(q, k, v, heads, scale, pv_int8, smooth_k, rows, fused_prep)
        return out.view(B, Nq, H, D).transpose(1, 2) if bhnd else out
    if bhnd:
        B, H, Nq, D = q.shape
        Nk = k.shape[2]
        assert H == heads and k.shape[:2] == v.shape[:2] == (B, H) and k.shape[2:] == v.shape[2:] == (Nk, D)
    else:
        B, Nq, C = q.shape
        Nk = k.shape[1]
        D = C // heads
        assert C == heads * D, "channels must be heads * head_dim"
    assert D in SUPPORTED_D, "head_dim %d not supported" % D
    if D == 128:
        assert pv_int8, "head_dim 128 has no fp32-PV reference kernel"
        if rows not in (2, 3):
            rows = DEFAULT_ROWS_128
    elif rows is None:
        rows = DEFAULT_ROWS or (3 if Nk >= 256 else 2)   # v3 (4 warps) for self-attn, v2 for 77-token cross-attn
    ext = get_ext()
    sc = (scale if scale is not None else D ** -0.5) * LOG2E
    qf, kf, vf = (x.float() for x in (q, k, v))           # fp32 inputs: no copy
    Nqp, Nkp = _pad_to(Nq, 64 if rows in (2, 3) else 16 * rows), _pad_to(Nk)
    if bhnd:
        # [B, H, N, D] views: the quant kernels take strides; the Python fallback path wants [B*H, N, D]
        q4, k4, v4 = qf, kf, vf
    else:
        q4 = qf.view(B, Nq, heads, D).transpose(1, 2); k4 = kf.view(B, Nk, heads, D).transpose(1, 2); v4 = vf.view(B, Nk, heads, D).transpose(1, 2)
    if not pv_int8 or not fused_prep:
        qh, kh, vh = (x.reshape(B * heads, -1, D) for x in (q4, k4, v4))
    mean = k4.mean(2).reshape(B * heads, D).contiguous() if smooth_k else None
    if fused_prep:
        Q8, sq = ext.quant_heads(_quant_in(qf, q4), None, heads, Nqp, sc)
        K8, sk = ext.quant_heads(_quant_in(kf, k4), mean, heads, Nkp, 1.0)
    else:
        if smooth_k:
            kh = kh - mean.view(B * heads, 1, D)
        Q8, sq = _q_rows(qh, sc, Nqp)
        K8, sk = _q_rows(kh, 1.0, Nkp)
    if pv_int8:
        # per (head, channel) max |v| without materializing |v| (vector_norm inf = amax of abs)
        sv = (torch.linalg.vector_norm(v4, float("inf"), dim=2).reshape(B * heads, D).clamp_min_(1e-8) / 127.0).contiguous()
        if fused_prep:
            Vt = ext.quant_vt(_quant_in(vf, v4), sv, heads, Nkp)
        else:
            Vt = torch.zeros(B * heads, D, Nkp, device=q.device, dtype=torch.int8)
            Vt[:, :, :Nk] = (vh / sv[:, None, :]).round_().clamp_(-127, 127).to(torch.int8).transpose(1, 2)
        Vf = torch.empty(0, device=q.device)
    else:
        sv = torch.empty(0, device=q.device); Vt = torch.empty(0, device=q.device, dtype=torch.int8)
        Vf = torch.zeros(B * heads, Nkp, D, device=q.device, dtype=torch.float32); Vf[:, :Nk] = vh
    out = ext.attn(Q8, sq, K8, sk, Vt, sv, Vf, B, heads, Nq, Nk, pv_int8, rows if pv_int8 else 4)  # rows: 2 selects attn_dp4a2
    out = out.to(q.dtype)
    return out.view(B, Nq, heads, D).transpose(1, 2) if bhnd else out


def _dp4a_attention_proven(q, k, v, heads, scale=None, pv_int8=True, smooth_k=True, rows=None, fused_prep=True):
    """GPU-proven (wan-chunk/standalone) version, used with PL_ATTN_OPT=0. q [B, Nq, H*D], k/v [B, Nk, H*D] (any float dtype, CUDA) -> [B, Nq, H*D] in q.dtype. No mask, head_dim D in SUPPORTED_D.
    D=128: int8 PV only (pv_int8 must be True); rows 3 = 8 query rows/thread on 128 threads, 2 = 4 rows on 256."""
    B, Nq, C = q.shape
    Nk = k.shape[1]
    D = C // heads
    assert D in SUPPORTED_D and C == heads * D, "head_dim %d not supported" % D
    if D == 128:
        assert pv_int8, "head_dim 128 has no fp32-PV reference kernel"
        if rows not in (2, 3):
            rows = DEFAULT_ROWS_128
    elif rows is None:
        rows = DEFAULT_ROWS or (3 if k.shape[1] >= 256 else 2)   # v3 (4 warps) for self-attn, v2 for 77-token cross-attn
    ext = get_ext()
    sc = (scale if scale is not None else D ** -0.5) * LOG2E
    qf, kf, vf = (x.float().contiguous() for x in (q, k, v))
    Nqp, Nkp = _pad_to(Nq, 64 if rows in (2, 3) else 16 * rows), _pad_to(Nk)
    if not pv_int8 or not fused_prep:
        qh = qf.view(B, Nq, heads, D).transpose(1, 2).reshape(B * heads, Nq, D)
        kh = kf.view(B, Nk, heads, D).transpose(1, 2).reshape(B * heads, Nk, D)
        vh = vf.view(B, Nk, heads, D).transpose(1, 2).reshape(B * heads, Nk, D)
    mean = kf.view(B, Nk, heads, D).mean(1).reshape(B * heads, D).contiguous() if smooth_k else None
    if fused_prep:
        Q8, sq = ext.quant_heads(qf, None, heads, Nqp, sc)
        K8, sk = ext.quant_heads(kf, mean, heads, Nkp, 1.0)
    else:
        if smooth_k:
            kh = kh - mean.view(B * heads, 1, D)
        Q8, sq = _q_rows(qh, sc, Nqp)
        K8, sk = _q_rows(kh, 1.0, Nkp)
    if pv_int8:
        sv = (vf.view(B, Nk, heads, D).abs().amax(1).reshape(B * heads, D).clamp_min_(1e-8) / 127.0).contiguous()
        if fused_prep:
            Vt = ext.quant_vt(vf, sv, heads, Nkp)
        else:
            Vt = torch.zeros(B * heads, D, Nkp, device=q.device, dtype=torch.int8)
            Vt[:, :, :Nk] = (vh / sv[:, None, :]).round_().clamp_(-127, 127).to(torch.int8).transpose(1, 2)
        Vf = torch.empty(0, device=q.device)
    else:
        sv = torch.empty(0, device=q.device); Vt = torch.empty(0, device=q.device, dtype=torch.int8)
        Vf = torch.zeros(B * heads, Nkp, D, device=q.device, dtype=torch.float32); Vf[:, :Nk] = vh
    out = ext.attn(Q8, sq, K8, sk, Vt, sv, Vf, B, heads, Nq, Nk, pv_int8, rows if pv_int8 else 4)  # rows: 2 selects attn_dp4a2
    return out.to(q.dtype)


def _quant_in(x3, x4):
    """Tensor handed to the strided quant kernels: a contiguous [B, N, H*D], else the [B, H, N, D] view (any strides
    with unit d stride and 16-byte aligned rows; otherwise a contiguous copy of it)."""
    if x3.dim() == 3 and x3.is_contiguous():
        return x3
    if x4.stride(-1) == 1 and all(st % 4 == 0 for st in x4.stride()[:3]):
        return x4
    return x4.contiguous()


# ---------------------------------------------------------------- framework-neutral hook: F.scaled_dot_product_attention
# Most PyTorch attention code (diffusers' AttnProcessor2_0, timm, plain nn.MultiheadAttention-free UNets) calls
# torch.nn.functional.scaled_dot_product_attention(q, k, v) with q/k/v [B, H, N, D]. While a patched model runs
# (engine.active_state() is set and has .attn_on), eligible calls go to the DP4A kernel; everything else (masks,
# dropout, causal, head_dim not 64/128, CPU) goes to the original function.
ATTN_STATS = {"int8": 0, "fallback": 0, "collapsed": 0}
_orig_sdpa = None
_hook_refs = 0
COLLAPSE_MIN = int(os.environ.get("PL_COLLAPSE_MIN", "8"))   # fold trailing identical key rows only if at least this many


def collapse_padding(key, value, min_fold=None):
    """Fold trailing identical key/value rows (padding) into one key with a +log(count) logit bias. Exact.

    Zero-padded text contexts (Wan: the umT5 embeds are zeros after the prompt, and the text projection + to_k/to_v
    (+bias) + RMSNorm turn every pad position into the SAME key and value row, ~485 of 512 for a short prompt) carry
    50-85% of the softmax mass on those identical rows. softmax over c identical copies of (k, v) equals one copy
    whose logit is raised by log(c), so attention over [real rows, one pad row with bias log(c)] is the same function
    with 4-16x fewer keys. It also removes the int8 failure mode: 8-bit P rounding of c identical small probabilities
    is perfectly correlated (one key's 3-30% rounding error times c), which put int8 cross-attention at 11-33%
    relative error (NOTES, 2026-10-25); the remaining rows are few enough that stock fp32 SDPA on them is cheaper
    than quantising Q for the int8 kernel.
    key/value [B, H, Nk, D] (any strides) -> (key', value', bias [1, 1, 1, Nk'], count) or None when fewer than
    min_fold rows fold. bias is in natural-log units for F.scaled_dot_product_attention's additive attn_mask."""
    import math
    if min_fold is None:
        min_fold = COLLAPSE_MIN
    Nk = key.shape[2]
    if Nk < 2 * min_fold:
        return None
    diff = ~((key == key[:, :, -1:, :]).all(-1) & (value == value[:, :, -1:, :]).all(-1))   # [B, H, Nk]
    idx = torch.arange(Nk, device=key.device)
    last = int(torch.where(diff, idx, idx.new_full((), -1)).amax().item())   # last row that differs, over all (b, h)
    keep = last + 2                   # rows 0..last+1; row last+1 is a pad row for every (b, h)
    count = Nk - keep + 1             # copies of that row (itself + the dropped tail)
    if count < min_fold:
        return None
    bias = torch.zeros(1, 1, 1, keep, dtype=key.dtype, device=key.device)
    bias[..., -1] = math.log(count)
    return key[:, :, :keep], value[:, :, :keep], bias, count


def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    st = engine.active_state()
    # cross-attention over a padded context: exact collapse of the identical pad rows, then stock SDPA on the few that
    # are left (independent of attn_on, so it also applies inside attention_skip modules and with attention=False)
    if (st is not None and st.enabled and getattr(st, "collapse_pad", True) and attn_mask is None and not is_causal
            and key.dim() == 4 and value.dim() == 4 and query.dim() == 4 and key.shape[2] != query.shape[2]   # cross only
            and key.shape[2:] == value.shape[2:] and key.shape[:2] == value.shape[:2]):
        c = collapse_padding(key, value)
        if c is not None:
            k2, v2, bias, _ = c
            ATTN_STATS["collapsed"] += 1
            if scale is not None:
                kw["scale"] = scale
            return _orig_sdpa(query, k2, v2, attn_mask=bias.to(query.dtype), dropout_p=dropout_p, is_causal=False, **kw)
    if (st is not None and st.enabled and getattr(st, "attn_on", False) and attn_mask is None and not is_causal
            and dropout_p == 0.0 and not kw.get("enable_gqa", False) and query.is_cuda and query.dim() == 4
            and key.dim() == 4 and value.dim() == 4 and query.shape[-1] in SUPPORTED_D
            and key.shape[-1] == value.shape[-1] == query.shape[-1] and query.shape[1] == key.shape[1] == value.shape[1]
            and query.shape[0] == key.shape[0] == value.shape[0] and key.shape[2] == value.shape[2]
            and query.shape[2] > 0 and key.shape[2] > 0                      # guard: empty query/key set
            and query.shape[0] * query.shape[1] <= 65535                     # guard: grid.y limit (B*H blocks)
            and key.shape[2] <= 65536                                       # guard: D=128 int32 PV accumulators
            and query.dtype == key.dtype == value.dtype and query.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and (query.shape[-1] == 64 or getattr(st, "attn_pv_int8", True))   # D=128: int8 PV kernel only
            and query.shape[2] >= getattr(st, "attn_min_tokens", 0)):
        out = _try_int8(query, key, value, scale, getattr(st, "attn_pv_int8", True))
        if out is not None:
            ATTN_STATS["int8"] += 1
            return out
    ATTN_STATS["fallback"] += 1
    if scale is not None:
        kw["scale"] = scale
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


def _try_int8(query, key, value, scale, pv_int8):
    """int8 attention on [B, H, N, D] tensors in place (no transpose copies), or None if the inputs are not finite
    (a NaN/inf token would poison its per-token scale and, through K smoothing / V's per-channel scale, the whole head)."""
    if ATTN_OPT and not (_finite(query) and _finite(key) and _finite(value)):
        return None
    return dp4a_attention(query, key, value, query.shape[1], scale=scale, pv_int8=pv_int8)


def _finite(x):
    # one fused reduction, no |x| temporary: the per-token amax the quant kernels compute is finite iff this is
    return torch.isfinite(torch.linalg.vector_norm(x.detach(), float("inf"))).item()


def hook_sdpa():
    """Route torch.nn.functional.scaled_dot_product_attention through _sdpa (reference counted; idempotent)."""
    global _orig_sdpa, _hook_refs
    F = torch.nn.functional
    if _hook_refs == 0:
        _orig_sdpa = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = _sdpa
    _hook_refs += 1


def unhook_sdpa():
    global _orig_sdpa, _hook_refs
    if _hook_refs == 0:
        return
    _hook_refs -= 1
    if _hook_refs == 0:
        F = torch.nn.functional
        if F.scaled_dot_product_attention is _sdpa:
            F.scaled_dot_product_attention = _orig_sdpa
        _orig_sdpa = None
