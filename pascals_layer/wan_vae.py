"""int8 DP4A decoder for the Wan 2.2 VAE (diffusers AutoencoderKLWan), Pascal (sm_61).

The decoder is ~95% causal Conv3d 3x3x3 (plus the 3x3 Conv2d after each nearest upsample). diffusers feeds every
causal conv T output frames plus the 2 cached frames before them, so each output frame t is
    y[t] = sum_{kt=0..2} conv2d(x[t + kt], W[:, :, kt])
i.e. one plain 2-D 3x3 conv over the three time slices stacked on the channel axis (3*C input channels). That goes
straight through Pascal's Layer's im2col + DP4A GEMM path: per-output-pixel (row) activation scale over all
27*C taps, per-output-channel weight scale, fp32 accumulate/bias. Weights are quantized once at patch time and the
fp32 originals of the patched convs are dropped (VRAM).

Kept on the stock fp32 path: conv_in (48 -> 1024, K not tile-aligned and cheap), conv_out (12 outputs), the 1x1x1
shortcut convs, the (3,1,1) time_conv in the temporal upsamplers, the mid-block attention and all norms --
together < 1.5% of the FLOPs.
"""
import logging
import torch
import torch.nn.functional as F

from . import engine

log = logging.getLogger("pascals_layer")

CHUNK_BYTES = 96 << 20


def _quant_rows(w2):
    """(N, K) fp32 -> int8 (Np, K) + per-row scale, N padded to 128."""
    N = w2.shape[0]
    Np = (N + 127) // 128 * 128
    if Np != N:
        w2 = F.pad(w2, (0, 0, 0, Np - N))
    return engine.get_ext().quant(w2.contiguous())


def conv2d_int8(xn, wq, ws, b, N, k, stride, pad, half_out):
    """xn: NHWC contiguous fp32/fp16 (B, H, W, C). Returns (B*Ho*Wo, N) in fp32 or fp16."""
    ext = engine.get_ext()
    B, H, W, C = xn.shape
    Ho, Wo = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    M, K = B * Ho * Wo, k * k * C
    rows = max(128, CHUNK_BYTES // K // 128 * 128)
    if M <= rows:
        aq, as_ = ext.im2col_quant(xn, 0, (M + 127) // 128 * 128, k, k, stride, pad)
        y = ext.gemm2(aq, wq, as_, ws, b, half_out)[:M]
    else:
        y = torch.empty(M, wq.shape[0], device=xn.device, dtype=torch.float16 if half_out else torch.float32)
        for m0 in range(0, M, rows):
            R = min(rows, (M - m0 + 127) // 128 * 128)
            aq, as_ = ext.im2col_quant(xn, m0, R, k, k, stride, pad)
            y[m0:m0 + R] = ext.gemm2(aq, wq, as_, ws, b, half_out)[:min(R, M - m0)]
    return y[:, :N], Ho, Wo


def _causal_pad(x, cache_x):
    if cache_x is not None:
        cache_x = cache_x.to(x.device)
        x = torch.cat([cache_x, x], dim=2)
        tpad = 2 - cache_x.shape[2]
    else:
        tpad = 2
    return F.pad(x, (0, 0, 0, 0, tpad, 0)) if tpad > 0 else x


class _Int8Causal3d:
    """forward replacement for WanCausalConv3d with kernel (3, 3, 3), stride 1, padding (1, 1, 1)."""

    def __init__(self, m, name, stats):
        w = m.weight.detach().float()
        N, C, KT, KH, KW = w.shape
        assert (KT, KH, KW) == (3, 3, 3) and m.stride == (1, 1, 1) and m._padding[4] == 2
        # im2col K order is (kh, kw, c') with c' = kt * C + c  (time slices stacked on the channel axis)
        w2 = w.permute(0, 3, 4, 2, 1).reshape(N, KH * KW * KT * C)
        self.wq, self.ws = _quant_rows(w2)
        self.b = m.bias.detach().float().contiguous() if m.bias is not None else None
        self.N, self.C, self.name, self.stats = N, C, name, stats
        self.pad_hw = m._padding[0]

    def __call__(self, m, x, cache_x=None):
        x = _causal_pad(x, cache_x)
        if x.dtype not in (torch.float16, torch.float32):
            x = x.float()
        B, C, Tin, H, W = x.shape
        assert B == 1
        T = Tin - 2
        # (T, H, W, 3C): frame t | t+1 | t+2 side by side on the channel axis
        xn = torch.cat([x[0, :, kt:kt + T].permute(1, 2, 3, 0) for kt in range(3)], dim=-1)
        y, Ho, Wo = conv2d_int8(xn, self.wq, self.ws, self.b, self.N, 3, 1, self.pad_hw, x.dtype == torch.float16)
        del xn
        self.stats["conv3d_int8"] = self.stats.get("conv3d_int8", 0) + 1
        return y.view(T, Ho, Wo, self.N).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


class _Fp32Causal3d:
    """Same decomposition in fp32: three cuDNN 3x3 Conv2d (Winograd) summed. Measured faster than both cuDNN's
    Conv3d and the int8 im2col path for the N=256 top-resolution convs (im2col bandwidth-bound there)."""

    def __init__(self, m, name, stats):
        w = m.weight.detach()
        self.w = [w[:, :, kt].contiguous() for kt in range(3)]     # (N, C, 3, 3) per time tap
        self.b = m.bias.detach().view(1, -1, 1, 1) if m.bias is not None else None
        self.N, self.name, self.stats = w.shape[0], name, stats
        self.pad_hw = m._padding[0]

    def __call__(self, m, x, cache_x=None):
        # one contiguous (Tin, C, H, W) frame stack (no padded NCTHW intermediate, no per-slice copies in conv2d)
        parts = [cache_x.to(x.device)[0].permute(1, 0, 2, 3)] if cache_x is not None else []
        parts.append(x[0].permute(1, 0, 2, 3))
        xs = torch.cat(parts, 0)
        tpad = 2 - (cache_x.shape[2] if cache_x is not None else 0)
        if tpad > 0:
            xs = F.pad(xs, (0, 0, 0, 0, 0, 0, tpad, 0))
        T = xs.shape[0] - 2
        y = None
        for kt in range(3):
            z = F.conv2d(xs[kt:kt + T], self.w[kt].to(xs.dtype), None, padding=self.pad_hw)
            y = z if y is None else y.add_(z)
        del xs, z
        if self.b is not None:
            y.add_(self.b.to(y.dtype))
        self.stats["conv3d_fp32x3"] = self.stats.get("conv3d_fp32x3", 0) + 1
        return y.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


class _Int8Conv2d:
    """forward replacement for the 3x3 nn.Conv2d after the nearest-exact upsample (input (B*T, C, H, W))."""

    def __init__(self, m, name, stats):
        w = m.weight.detach().float()
        N, C, KH, KW = w.shape
        assert (KH, KW) == (3, 3) and m.stride == (1, 1) and m.padding == (1, 1)
        self.wq, self.ws = _quant_rows(w.permute(0, 2, 3, 1).reshape(N, KH * KW * C))
        self.b = m.bias.detach().float().contiguous() if m.bias is not None else None
        self.N, self.name, self.stats = N, name, stats

    def __call__(self, m, x):
        if x.dtype not in (torch.float16, torch.float32):
            x = x.float()
        B = x.shape[0]
        xn = x.permute(0, 2, 3, 1).contiguous()
        y, Ho, Wo = conv2d_int8(xn, self.wq, self.ws, self.b, self.N, 3, 1, 1, x.dtype == torch.float16)
        self.stats["conv2d_int8"] = self.stats.get("conv2d_int8", 0) + 1
        return y.view(B, Ho, Wo, self.N).permute(0, 3, 1, 2).contiguous()


def patch_wan_decoder(vae, device="cuda", keep=("conv_in", "conv_out"), conv2d=False, drop_fp32=True, min_out_int8=512):
    """Replace the decoder's 3x3x3 causal convs (and the 3x3 upsample Conv2ds) with int8 DP4A versions.
    Call AFTER vae.decoder is on `device`. `keep`: substrings of module names left on fp32. Returns stats dict."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d
    torch.backends.cudnn.benchmark = False   # True grabbed GBs of trial workspace on the 4 GB card (OOM)
    stats = {"conv3d_int8": 0, "conv3d_fp32x3": 0, "conv2d_int8": 0, "patched": [], "kept": []}
    int8_bytes = 0
    for name, m in vae.decoder.named_modules():
        if any(k in name for k in keep):
            if isinstance(m, (WanCausalConv3d, torch.nn.Conv2d)):
                stats["kept"].append(name)
            continue
        if isinstance(m, WanCausalConv3d) and tuple(m.kernel_size) == (3, 3, 3) and m.in_channels % 64 == 0:
            # int8 im2col pays off when each im2col byte feeds >= 1024 MACs (out_channels >= 512); the N=256
            # top-resolution convs are bandwidth-bound there and run faster as 3 fp32 Winograd Conv2ds
            impl = _Int8Causal3d(m, name, stats) if m.out_channels >= min_out_int8 else _Fp32Causal3d(m, name, stats)
        elif conv2d and type(m) is torch.nn.Conv2d and tuple(m.kernel_size) == (3, 3) and m.in_channels % 64 == 0 \
                and m.stride == (1, 1):
            impl = _Int8Conv2d(m, name, stats)
        else:
            if isinstance(m, (WanCausalConv3d, torch.nn.Conv2d)):
                stats["kept"].append(name)
            continue
        m.forward = (lambda impl, mod: (lambda *a, **kw: impl(mod, *a, **kw)))(impl, m)
        m._pl_int8 = impl
        int8_bytes += impl.wq.numel() if hasattr(impl, "wq") else 0
        if drop_fp32:
            m.weight = torch.nn.Parameter(torch.empty(0, device=m.weight.device), requires_grad=False)
        stats["patched"].append(name)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        stats["vram_after_patch_mb"] = round(torch.cuda.memory_allocated() / 2**20)
    log.info("Wan VAE int8: %d convs on DP4A (%.0f MB int8), %d kept fp32: %s; VRAM after patch %s MB",
             len(stats["patched"]), int8_bytes / 2**20, len(stats["kept"]), ", ".join(stats["kept"]),
             stats.get("vram_after_patch_mb"))
    return stats
