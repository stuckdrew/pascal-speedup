"""GPU numerics + microbench for the DP4A attention, head_dim 64 (SDXL) and 128 (Wan 2.2 5B).

    python tests/test_attn_gpu.py [numerics|bench|edge|split|all]      (sm_61/sm_70 only; run only when the GPU is idle)

numerics: DP4A attention vs fp32 SDPA (per-head math reference) -> cosine + max abs error per shape; target cos >= 0.99.
          Two input kinds: "randn" (unit Gaussian q/k/v: flat softmax) and "peaky" (q/k scaled x3 plus a shared K offset
          per head: sharp softmax, exercises K smoothing). Also checks the SDPA hook routes D=64/128 and falls back otherwise.
bench:    full call (quant prep + kernel) vs stock F.scaled_dot_product_attention in fp32 (and fp16 for reference).
edge:     hook guards (empty, non-finite, B*H > 65535 -> stock SDPA; fp16/bf16 and B > 1 routed) and numerics on
          Nq/Nk = 1, all-equal rows, an outlier amax channel, a dominant key.
split:    prep-only vs kernel-only time on the Wan shapes (how much of the full call is quantization).
Results append to results/attn_d128.jsonl (PL_ATTN_RESULTS=attn_opt.jsonl for the attn-opt branch).
"""
import os, sys, json, time, pathlib, statistics
os.environ.setdefault("PL_ATTN_OPT", "1")   # the engine default; =0 tests the proven path (opt-only edge cases skipped)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pascals_layer import attn as A, engine  # noqa: E402

OUT = ROOT / "results" / os.environ.get("PL_ATTN_RESULTS", "attn_d128.jsonl")
DEV = "cuda"
FP16 = os.environ.get("PL_BENCH_FP16") == "1"   # stock fp16 SDPA reference (slow on Pascal; off by default)

# (name, B, H, Nq, Nk, D)
NUM_SHAPES = [
    ("sdxl self 4096 h10", 1, 10, 4096, 4096, 64),
    ("sdxl self 1024 h20", 1, 20, 1024, 1024, 64),
    ("sdxl cross 4096x77 h10", 1, 10, 4096, 77, 64),
    ("d64 odd 1000x999 h4 b2", 2, 4, 1000, 999, 64),
    ("wan self 3211 h24", 1, 24, 3211, 3211, 128),
    ("wan cross 3211x512 h24", 1, 24, 3211, 512, 128),
    ("d128 odd 1000x999 h4 b2", 2, 4, 1000, 999, 128),
    ("d128 tiny 5x3 h2", 1, 2, 5, 3, 128),
    ("d128 self 4096 h8", 1, 8, 4096, 4096, 128),
]
BENCH_SHAPES = [
    ("sdxl self 4096 h10", 1, 10, 4096, 4096, 64),
    ("sdxl cross 4096x77 h10", 1, 10, 4096, 77, 64),
    ("wan self 3211 h24", 1, 24, 3211, 3211, 128),
    ("wan cross 3211x512 h24", 1, 24, 3211, 512, 128),
]


def make(B, H, Nq, Nk, D, kind, g):
    q = torch.randn(B, H, Nq, D, device=DEV, generator=g)
    k = torch.randn(B, H, Nk, D, device=DEV, generator=g)
    v = torch.randn(B, H, Nk, D, device=DEV, generator=g)
    if kind == "peaky":
        q = q * 3
        k = k * 3 + 4 * torch.randn(1, H, 1, D, device=DEV, generator=g)   # shared per-head offset -> K smoothing matters
        v = v + 0.5 * torch.randn(1, H, 1, D, device=DEV, generator=g)
    return q, k, v


def ref(q, k, v):
    """fp32 math SDPA one head at a time (keeps the logits matrix small on a 4 GB card)."""
    out = torch.empty_like(q)
    sc = q.shape[-1] ** -0.5
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            s = (q[b, h] @ k[b, h].T) * sc
            out[b, h] = torch.softmax(s, -1) @ v[b, h]
    return out


def ours(q, k, v, rows=None):
    B, H, Nq, D = q.shape
    Nk = k.shape[2]
    o = A.dp4a_attention(q.transpose(1, 2).reshape(B, Nq, H * D), k.transpose(1, 2).reshape(B, Nk, H * D),
                         v.transpose(1, 2).reshape(B, Nk, H * D), H, rows=rows)
    return o.view(B, Nq, H, D).transpose(1, 2)


def numerics(rows128=(3, 2)):
    g = torch.Generator(DEV).manual_seed(0)
    res = []
    for name, B, H, Nq, Nk, D in NUM_SHAPES:
        for kind in ("randn", "peaky"):
            q, k, v = make(B, H, Nq, Nk, D, kind, g)
            r = ref(q, k, v)
            for rows in (rows128 if D == 128 else (None,)):
                o = ours(q, k, v, rows)
                cos = F.cosine_similarity(o.flatten().double(), r.flatten().double(), 0).item()
                row = {"test": "numerics", "shape": name, "kind": kind, "D": D, "rows": rows, "cos": round(cos, 6),
                       "max_abs": round((o - r).abs().max().item(), 5), "ref_absmax": round(r.abs().max().item(), 4),
                       "pass": cos >= 0.99}
                res.append(row); print(json.dumps(row), flush=True)
            del q, k, v, r
    return res


def hook_check():
    """_sdpa routes D=64/128 (no mask) to int8 and falls back for D=80, masks, and causal."""
    class St: enabled = True; attn_on = True; attn_pv_int8 = True; attn_min_tokens = 0
    A.hook_sdpa()
    prev = engine._ACTIVE
    engine._ACTIVE = St()
    try:
        g = torch.Generator(DEV).manual_seed(1)
        out = {}
        for D in (64, 128, 80):
            q, k, v = make(1, 2, 300, 300, D, "randn", g)
            before = dict(A.ATTN_STATS)
            o = F.scaled_dot_product_attention(q, k, v)
            routed = A.ATTN_STATS["int8"] - before["int8"]
            cos = F.cosine_similarity(o.flatten(), ref(q, k, v).flatten(), 0).item()
            out["D%d" % D] = {"int8_calls": routed, "cos": round(cos, 5)}
        q, k, v = make(1, 2, 300, 300, 128, "randn", g)
        before = A.ATTN_STATS["int8"]
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones(300, 300, dtype=torch.bool, device=DEV))
        out["masked_or_causal_int8_calls"] = A.ATTN_STATS["int8"] - before
    finally:
        engine._ACTIVE = prev
        A.unhook_sdpa()
    ok = (out["D64"]["int8_calls"] == 1 and out["D128"]["int8_calls"] == 1 and out["D80"]["int8_calls"] == 0
          and out["masked_or_causal_int8_calls"] == 0)
    row = {"test": "hook", **out, "pass": ok}
    print(json.dumps(row), flush=True)
    return [row]


def timed(fn, n=5):
    for _ in range(1):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def bench():
    g = torch.Generator(DEV).manual_seed(2)
    res = []
    for name, B, H, Nq, Nk, D in BENCH_SHAPES:
        q, k, v = make(B, H, Nq, Nk, D, "randn", g)
        ops = 4 * B * H * Nq * Nk * D
        row = {"test": "bench", "shape": name, "D": D}
        row["sdpa_fp32_ms"] = round(timed(lambda: F.scaled_dot_product_attention(q, k, v)), 2)
        if FP16:
            qh, kh, vh = q.half(), k.half(), v.half()
            row["sdpa_fp16_ms"] = round(timed(lambda: F.scaled_dot_product_attention(qh, kh, vh)), 2)
            del qh, kh, vh
        for rows in ((3, 2) if D == 128 else (None,)):
            tag = "dp4a" if rows is None else "dp4a_r%d" % rows
            row[tag + "_ms"] = round(timed(lambda: ours(q, k, v, rows)), 2)
            row[tag + "_x_vs_fp32"] = round(row["sdpa_fp32_ms"] / row[tag + "_ms"], 2)
            row[tag + "_tops_eq"] = round(ops / row[tag + "_ms"] / 1e9, 2)
        res.append(row); print(json.dumps(row), flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    return res


def edge():
    """Hook guards + corner-case numerics (the Opus review list). Small shapes; a few seconds."""
    class St: enabled = True; attn_on = True; attn_pv_int8 = True; attn_min_tokens = 0
    A.hook_sdpa()
    prev = engine._ACTIVE
    engine._ACTIVE = St()
    rows = []
    def routed(fn):
        before = dict(A.ATTN_STATS); o = fn(); return o, A.ATTN_STATS["int8"] - before["int8"]
    def rec(name, ok, **kw):
        row = {"test": "edge", "case": name, "pass": bool(ok), **kw}; rows.append(row); print(json.dumps(row), flush=True)
    try:
        g = torch.Generator(DEV).manual_seed(3)
        q, k, v = make(1, 2, 64, 64, 128, "randn", g)
        # guards -> stock SDPA, same result shape, no exception
        o, n = routed(lambda: F.scaled_dot_product_attention(q[:, :, :0], k, v)); rec("Nq=0 falls back", n == 0 and o.shape[2] == 0)
        o, n = routed(lambda: F.scaled_dot_product_attention(q, k[:, :, :0], v[:, :, :0])); rec("Nk=0 falls back", n == 0 and o.shape == q.shape)
        if A.ATTN_OPT:   # the non-finite input check is an attn-opt feature; the proven path never had it
            kn = k.clone(); kn[0, 0, 3, 5] = float("nan")
            o, n = routed(lambda: F.scaled_dot_product_attention(q, kn, v)); rec("NaN key falls back", n == 0)
            vi = v.clone(); vi[0, 1, 0, 0] = float("inf")
            o, n = routed(lambda: F.scaled_dot_product_attention(q, k, vi)); rec("inf value falls back", n == 0)
        else:
            print("NaN/inf fallback cases skipped (PL_ATTN_OPT=0: opt-only non-finite check)", flush=True)
        ql, kl, vl = make(1, 1, 8, 65600, 128, "randn", g)   # Nk > 65536: int32 PV accumulator bound
        o, n = routed(lambda: F.scaled_dot_product_attention(ql, kl, vl)); rec("Nk=65600 d128 falls back", n == 0)
        del ql, kl, vl
        qb, kb, vb = make(1, 65536, 1, 1, 64, "randn", g)    # B*H = 65536 > grid.y limit
        # stock SDPA's fused kernels can't launch B*H=65536 either (grid.y; 'invalid configuration argument' on the
        # 1050 Ti, 65535 is fine), so the fallback runs on the math backend; the hook guard is what is under test
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            o, n = routed(lambda: F.scaled_dot_product_attention(qb, kb, vb))
        rec("B*H=65536 falls back", n == 0 and o.shape == qb.shape)
        del qb, kb, vb
        # routed cases: dtypes, batch > 1
        for dt in (torch.float16, torch.bfloat16):
            q2, k2, v2 = make(2, 3, 200, 150, 128, "peaky", g)
            o, n = routed(lambda: F.scaled_dot_product_attention(q2.to(dt), k2.to(dt), v2.to(dt)))
            cos = F.cosine_similarity(o.float().flatten(), ref(q2, k2, v2).flatten(), 0).item()
            rec("hook %s B=2 H=3 200x150 d128" % str(dt).split(".")[1], n == 1 and o.dtype == dt and cos >= 0.999, cos=round(cos, 6))
        q2, k2, v2 = make(3, 2, 100, 100, 64, "randn", g)
        o, n = routed(lambda: F.scaled_dot_product_attention(q2, k2, v2))
        cos = F.cosine_similarity(o.flatten(), ref(q2, k2, v2).flatten(), 0).item(); rec("hook B=3 d64", n == 1 and cos >= 0.999, cos=round(cos, 6))
        # non-contiguous [B, H, N, D] (the transpose(1, 2) view diffusers hands SDPA) must route without a copy
        qt = torch.randn(1, 50, 2, 128, device=DEV, generator=g).transpose(1, 2)
        kt = torch.randn(1, 40, 2, 128, device=DEV, generator=g).transpose(1, 2)
        vt = torch.randn(1, 40, 2, 128, device=DEV, generator=g).transpose(1, 2)
        o, n = routed(lambda: F.scaled_dot_product_attention(qt, kt, vt))
        cos = F.cosine_similarity(o.flatten(), ref(qt, kt, vt).flatten(), 0).item(); rec("hook transposed view d128", n == 1 and cos >= 0.999, cos=round(cos, 6))
    finally:
        engine._ACTIVE = prev
        A.unhook_sdpa()
    # corner-case numerics through dp4a_attention directly (D=128 unless noted)
    def num(name, q, k, v, rows=None, thr=0.999):
        o = ours(q, k, v, rows); r = ref(q, k, v)
        cos = F.cosine_similarity(o.flatten().double(), r.flatten().double(), 0).item()
        rec(name, cos >= thr and torch.isfinite(o).all().item(), cos=round(cos, 6), max_abs=round((o - r).abs().max().item(), 5))
    g = torch.Generator(DEV).manual_seed(4)
    for D in (64, 128):
        q, k, v = make(1, 2, 1, 1, D, "randn", g); num("Nq=Nk=1 d%d" % D, q, k, v)
        q, k, v = make(1, 2, 1, 300, D, "peaky", g); num("Nq=1 Nk=300 d%d" % D, q, k, v)
        q, k, v = make(1, 2, 300, 1, D, "peaky", g); num("Nq=300 Nk=1 d%d" % D, q, k, v)
        q, k, v = make(1, 2, 256, 256, D, "randn", g)
        num("all-equal q rows d%d" % D, q[:, :, :1].expand_as(q).contiguous(), k, v)
        num("all-equal k rows d%d" % D, q, k[:, :, :1].expand_as(k).contiguous(), v)
        k2 = k.clone(); k2[:, :, :, 7] *= 40.0; q2 = q.clone(); q2[:, :, :, 7] *= 40.0
        num("outlier amax channel 7 (x40 in q and k) d%d" % D, q2, k2, v, thr=0.995)
        v2 = v.clone(); v2[:, :, :, 3] *= 100.0
        num("outlier v channel 3 (x100) d%d" % D, q, k, v2)
        k3 = k.clone(); k3[:, :, 17] = q[:, :, 5] * 6.0          # key 17 dominates for query 5, strong for others
        num("dominant key d%d" % D, q, k3, v, thr=0.995)
        q4 = q * 20.0                                               # very sharp softmax (near one-hot rows)
        num("sharp softmax x20 d%d" % D, q4, k, v, thr=0.995)
        if D == 128:
            # keys sorted by score for query 0: the running max moves on every tile (slow path every tile)
            qs, ks, vs = make(1, 1, 64, 2048, D, "peaky", g)
            order = (qs[0, 0, 0] @ ks[0, 0].T).argsort()
            num("rising max every tile d128", qs, ks[:, :, order].contiguous(), vs[:, :, order].contiguous())
            qg, kg, vg = make(1, 1, 64, 60000, D, "randn", g)   # long keys: accumulator magnitude near the bound
            num("Nk=60000 d128", qg, kg, vg); del qg, kg, vg
    return rows


def split():
    """Prep vs kernel time on the Wan shapes: full call, quant-only (no attn kernel), kernel-only (pre-quantized)."""
    g = torch.Generator(DEV).manual_seed(5)
    rows = []
    ext = A.get_ext()
    for name, B, H, Nq, Nk, D in [s for s in BENCH_SHAPES if s[5] == 128]:
        q, k, v = make(B, H, Nq, Nk, D, "randn", g)
        qf, kf, vf = (x.transpose(1, 2).reshape(B, -1, H * D).contiguous() for x in (q, k, v))
        row = {"test": "split", "shape": name, "D": D}
        row["full_bhnd_ms"] = round(timed(lambda: A.dp4a_attention(q, k, v, H)), 2)          # hook path: [B,H,N,D] in place
        row["full_bnc_ms"] = round(timed(lambda: A.dp4a_attention(qf, kf, vf, H)), 2)        # old entry: [B,N,H*D]
        Nqp, Nkp = A._pad_to(Nq), A._pad_to(Nk)
        sc = D ** -0.5 * A.LOG2E
        def prep():
            mean = k.mean(2).reshape(B * H, D).contiguous()
            Q8, sq = ext.quant_heads(q, None, H, Nqp, sc); K8, sk = ext.quant_heads(k, mean, H, Nkp, 1.0)
            sv = (torch.linalg.vector_norm(v, float("inf"), dim=2).reshape(B * H, D).clamp_min_(1e-8) / 127.0).contiguous()
            Vt = ext.quant_vt(v, sv, H, Nkp)
            return Q8, sq, K8, sk, Vt, sv
        row["prep_ms"] = round(timed(prep), 2)
        Q8, sq, K8, sk, Vt, sv = prep(); Vf = torch.empty(0, device=DEV)
        for r in (2, 3):
            row["kernel_r%d_ms" % r] = round(timed(lambda: ext.attn(Q8, sq, K8, sk, Vt, sv, Vf, B, H, Nq, Nk, True, r)), 2)
            row["kernel_r%d_tops_eq" % r] = round(4 * B * H * Nq * Nk * D / row["kernel_r%d_ms" % r] / 1e9, 2)
        rows.append(row); print(json.dumps(row), flush=True)
        del q, k, v, qf, kf, vf, Q8, K8, Vt
        torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    A.get_ext()
    print("ext ready %.1fs" % (time.time() - t0), flush=True)
    rows = []
    if what in ("numerics", "all"):
        rows += numerics() + hook_check()
    if what in ("edge", "all"):
        rows += edge()
    if what in ("bench", "all"):
        rows += bench()
    if what in ("split", "all"):
        rows += split()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    with open(OUT, "a") as f:
        for r in rows:
            f.write(json.dumps({"when": stamp, **r}) + "\n")
    bad = [r for r in rows if r.get("pass") is False]
    print("FAILED: %d" % len(bad) if bad else "all checks passed", "(%.0fs)" % (time.time() - t0))
