"""GPU numerics + microbench for the gemm-opt Linear path (padded single-read quant, quant reuse, tanh-GELU epilogue
with per-row absmax hand-off).

    python tests/test_gemm_gpu.py [numerics|model|bench|all]

Uses the one engine cache (~/.cache/pascals-layer, or PASCALS_LAYER_CACHE). With PL_GEMM_OPT=0 (proven ext, which has
no quant_pad / gemm2e) numerics and bench are skipped; model still runs.
numerics: kernel level, old path (F.pad + quant + gemm2 + torch gelu) vs new (quant_pad / gemm2e / quant_pad+rmax):
          quant_pad must be bit-identical to pad+quant; the row max must equal amax exactly; the fused GELU must be
          within a few fp32 ulp of torch's gelu(approximate="tanh") and the int8 after it within 1 LSB on a handful of
          elements at most.
model:    a Wan-shaped mini block (3 Linears sharing one input, ffn proj -> GELU(tanh) -> down) through patch():
          fused (default) vs PL_FUSE_GELU=0 PL_REUSE_QUANT=0 semantics, both vs the fp32 module.
bench:    per-shape ms of the full Linear call chain (old vs new) at the Wan and SDXL shapes, plus the ffn chain.
Results append to results/gemm_opt.jsonl (PL_GEMM_RESULTS overrides the file name).
"""
import os, sys, json, time, pathlib, statistics
os.environ.setdefault("PL_GEMM_OPT", "1")   # the engine default; =0 tests the proven path (opt-only cases skipped)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pascals_layer import engine  # noqa: E402

OUT = ROOT / "results" / os.environ.get("PL_GEMM_RESULTS", "gemm_opt.jsonl")
DEV = "cuda"

# (name, M, K, N, half activations)
WAN = [("wan qkv/out 3211x3072x3072", 3211, 3072, 3072, False),
       ("wan ffn up 3211x3072x14336", 3211, 3072, 14336, False),
       ("wan ffn down 3211x14336x3072", 3211, 14336, 3072, False),
       ("wan cross kv 512x3072x3072", 512, 3072, 3072, False)]
SDXL = [("sdxl 4096x640x640", 4096, 640, 640, True),
        ("sdxl ffn up 4096x640x5120", 4096, 640, 5120, True),
        ("sdxl ffn down 4096x2560x640", 4096, 2560, 640, True),
        ("sdxl 1024x1280x1280", 1024, 1280, 1280, True),
        ("sdxl ffn up 1024x1280x10240", 1024, 1280, 10240, True),
        ("sdxl ffn down 1024x5120x1280", 1024, 5120, 1280, True)]


def log(row):
    row = {"when": time.strftime("%Y-%m-%d %H:%M"), **row}
    print(json.dumps(row), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")


def t(fn, n=15):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def mk(M, K, N, half, g):
    dt = torch.float16 if half else torch.float32
    x = torch.randn(M, K, device=DEV, generator=g).to(dt)
    w = (torch.randn(N, K, device=DEV, generator=g) * 0.02)
    b = torch.randn(N, device=DEV, generator=g) * 0.1
    return x, w, b


def old_linear(ext, x, wq, ws, b, Mp, gelu=False):
    """The standalone-branch path: fp pad copy, two-read quant, gemm2, torch gelu, then the consumer's quant."""
    M = x.shape[0]
    xp = F.pad(x, (0, 0, 0, Mp - M)) if Mp != M else x
    xq, xs = ext.quant(xp)
    y = ext.gemm2(xq, wq, xs, ws, b, x.dtype == torch.float16)
    if gelu:
        y = F.gelu(y, approximate="tanh")
    return y


def numerics():
    ext = engine.get_ext()
    g = torch.Generator(device=DEV).manual_seed(0)
    worst = {}
    for name, M, K, N, half in WAN + SDXL:
        x, w, b = mk(M, K, N, half, g)
        Mp = (M + 127) // 128 * 128
        wq, ws = ext.quant(w)
        # 1. padded quant == pad + quant (bit-identical)
        xq_old, xs_old = ext.quant(F.pad(x, (0, 0, 0, Mp - M)) if Mp != M else x)
        xq_new, xs_new = ext.quant_pad(x, Mp, None)
        # int8 bit-identical on every row, scales bit-identical on the M real rows; padding rows M..Mp-1 get scale 0
        # by design (kernel_src.py quant_pad) where the old pad+quant wrote the 1e-8/127 epsilon. Both give 0 outputs.
        assert torch.equal(xq_old, xq_new) and torch.equal(xs_old[:M], xs_new[:M]), name + ": quant_pad != pad+quant"
        assert not xs_new[M:].any(), name + ": quant_pad padding-row scale not 0"
        # 2. gemm2e epi=0 == gemm2 (bit-identical), row max == amax of the stored output (exact)
        y_old = ext.gemm2(xq_new, wq, xs_new, ws, b, half)
        rmax = torch.zeros(Mp, device=DEV)
        y_new = ext.gemm2e(xq_new, wq, xs_new, ws, b, half, 0, rmax)
        assert torch.equal(y_old, y_new), name + ": gemm2e(epi=0) != gemm2"
        amax = y_new.float().abs().amax(1)
        assert torch.equal(amax, rmax), name + ": row max != amax"
        # 3. quant with a known row max == plain quant (bit-identical: same scale, same rounding)
        q_a, s_a = ext.quant_pad(y_new[:M].contiguous(), Mp, None)
        q_b, s_b = ext.quant_pad(y_new[:M].contiguous(), Mp, rmax)
        assert torch.equal(q_a, q_b) and torch.equal(s_a, s_b), name + ": quant with rmax != plain quant"
        # 4. fused tanh-GELU vs torch (fp32 ulp-level), and its int8 after the consumer's quant
        rmax.zero_()
        y_f = ext.gemm2e(xq_new, wq, xs_new, ws, b, half, 1, rmax)
        y_t = F.gelu(y_old.float(), approximate="tanh").to(y_old.dtype)
        d = (y_f.float() - y_t.float()).abs()
        rel = (d / y_t.float().abs().clamp_min(1e-3)).max().item()
        q_f, s_f = ext.quant_pad(y_f[:M].contiguous(), Mp, rmax)
        q_t, s_t = ext.quant_pad(y_t[:M].contiguous(), Mp, None)
        lsb = (q_f.int() - q_t.int()).abs()
        row = {"test": "numerics", "shape": name, "gelu_max_abs_diff": d.max().item(), "gelu_max_rel_diff": rel,
               "gelu_int8_frac_differing": (lsb > 0).float().mean().item(), "gelu_int8_max_lsb": lsb.max().item(),
               "scale_max_rel_diff": ((s_f - s_t).abs() / s_t.clamp_min(1e-12)).max().item(),
               "exact": ["quant_pad", "gemm2e_epi0", "rowmax", "quant_rmax"]}
        log(row)
        worst[name] = row
        assert lsb.max().item() <= 1 and row["gelu_int8_frac_differing"] < 0.01, name + ": fused GELU drifts"
    print("numerics OK")


class MiniBlock(torch.nn.Module):
    """blocks.0: three Linears on one input (q/k/v), ffn proj -> GELU(tanh) -> down. Names match BLOCK_RE / diffusers."""
    def __init__(self, dim=3072, inner=14336):
        super().__init__()
        from diffusers.models.activations import GELU
        self.to_q = torch.nn.Linear(dim, dim); self.to_k = torch.nn.Linear(dim, dim); self.to_v = torch.nn.Linear(dim, dim)
        self.ffn = torch.nn.ModuleList([GELU(dim, inner, approximate="tanh"), torch.nn.Dropout(0.0), torch.nn.Linear(inner, dim)])

    def forward(self, x):
        h = self.to_q(x) + self.to_k(x) + self.to_v(x)
        for m in self.ffn:
            h = m(h)
        return h


class Wrap(torch.nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blocks = torch.nn.ModuleList([blk])

    def forward(self, x):
        return self.blocks[0](x)


def model(M=3211, dim=1024, inner=4096):
    import pascals_layer
    g = torch.Generator(device="cpu").manual_seed(1)
    net = Wrap(MiniBlock(dim, inner)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * (0.02 if p.dim() == 2 else 0.1))
    x = torch.randn(1, M, dim, generator=g)
    net = net.to(DEV); x = x.to(DEV)
    with torch.no_grad():
        ref = net(x).clone()
    outs = {}
    for fuse, reuse in ((True, True), (False, False)):
        engine.FUSE_GELU, engine.REUSE_QUANT = fuse, reuse
        h = pascals_layer.patch(net, device=DEV)
        h.state.fuse_gelu, h.state.reuse_quant = fuse, reuse
        with torch.no_grad():
            y = net(x).clone()
            y2 = net(x).clone()
        st = h.state
        c = dict(st.counts)
        pascals_layer.release()
        assert torch.equal(y, y2), "patched run not deterministic across calls"
        outs[(fuse, reuse)] = y
        rel = ((y - ref).norm() / ref.norm()).item()
        log({"test": "model", "fuse_gelu": fuse, "reuse_quant": reuse, "M": M, "dim": dim, "inner": inner,
             "rel_frob_vs_fp32": rel, "counts": c})
        if fuse:
            assert c.get("gelu_fused", 0) >= 2 and c.get("quant_pre", 0) >= 2, "GELU epilogue not taken: %s" % c
        if reuse:
            assert c.get("quant_reuse", 0) >= 4, "quant reuse not taken: %s" % c
        assert rel < 0.05, "int8 path drifted from fp32: %.4f" % rel
    a, b = outs[(True, True)], outs[(False, False)]
    log({"test": "model", "fused_vs_unfused_rel_frob": ((a - b).norm() / b.norm()).item(),
         "fused_vs_unfused_max_abs": (a - b).abs().max().item(), "note": "quant reuse is exact; only the in-kernel tanhf differs"})
    print("model OK")


def bench():
    ext = engine.get_ext()
    g = torch.Generator(device=DEV).manual_seed(0)
    for name, M, K, N, half in WAN + SDXL:
        x, w, b = mk(M, K, N, half, g)
        Mp = (M + 127) // 128 * 128
        wq, ws = ext.quant(w)
        old = t(lambda: old_linear(ext, x, wq, ws, b, Mp))
        xq, xs = ext.quant_pad(x, Mp, None)
        new = t(lambda: _new_linear(ext, x, wq, ws, b, Mp, half))
        gemm_only = t(lambda: ext.gemm2(xq, wq, xs, ws, b, half))
        quant_old = t(lambda: ext.quant(F.pad(x, (0, 0, 0, Mp - M)) if Mp != M else x))
        quant_new = t(lambda: ext.quant_pad(x, Mp, None))
        log({"test": "bench", "shape": name, "M": M, "K": K, "N": N, "half": half, "old_ms": round(old, 3), "new_ms": round(new, 3),
             "gemm_ms": round(gemm_only, 3), "tops": round(2 * M * N * K / gemm_only / 1e9, 2),
             "quant_old_ms": round(quant_old, 3), "quant_new_ms": round(quant_new, 3)})
    # ffn chain: up (+GELU) -> quant for down -> down
    for name, M, K, N, half in [("wan ffn chain", 3211, 3072, 14336, False), ("sdxl ffn chain (plain gelu, not geglu)", 4096, 640, 5120, True)]:
        x, w1, b1 = mk(M, K, N, half, g)
        w2 = torch.randn(K, N, device=DEV, generator=g) * 0.02; b2 = torch.randn(K, device=DEV, generator=g) * 0.1
        Mp = (M + 127) // 128 * 128
        w1q, w1s = ext.quant(w1); w2q, w2s = ext.quant(w2)

        def chain_old():
            y = old_linear(ext, x, w1q, w1s, b1, Mp, gelu=True)[:M].contiguous()
            return old_linear(ext, y, w2q, w2s, b2, Mp)

        def chain_new():
            xq, xs = ext.quant_pad(x, Mp, None)
            rmax = torch.zeros(Mp, device=DEV)
            y = ext.gemm2e(xq, w1q, xs, w1s, b1, half, 1, rmax)
            yq, ys = ext.quant_pad(y[:M].contiguous(), Mp, rmax)
            return ext.gemm2(yq, w2q, ys, w2s, b2, half)
        o, n = t(chain_old, 8), t(chain_new, 8)
        log({"test": "bench", "shape": name, "M": M, "K": K, "N": N, "half": half, "old_ms": round(o, 3), "new_ms": round(n, 3),
             "note": "up GEMM + GELU + quant + down GEMM"})
    print("bench done")


def _new_linear(ext, x, wq, ws, b, Mp, half):
    xq, xs = ext.quant_pad(x, Mp, None)
    return ext.gemm2(xq, wq, xs, ws, b, half)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    assert torch.cuda.is_available(), "GPU test"
    opt = engine.GEMM_OPT   # proven ext (PL_GEMM_OPT=0) has no quant_pad / gemm2e: skip the opt-only kernel cases
    if what in ("numerics", "all"):
        numerics() if opt else print("numerics skipped (PL_GEMM_OPT=0: opt-only quant_pad/gemm2e)")
    if what in ("model", "all"):
        model()
    if what in ("bench", "all"):
        bench() if opt else print("bench skipped (PL_GEMM_OPT=0: opt-only quant_pad/gemm2e)")
