"""CPU-only sanity test for the pascals_layer core. Never touches a GPU: CUDA is hidden before torch is imported.

    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_cpu_sanity.py      (or: python tests/test_cpu_sanity.py)
"""
import os, re, sys, pathlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # must precede any torch import
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import pascals_layer  # noqa: E402

FORBIDDEN = re.compile(r"^\s*(import|from)\s+(comfy\w*|folder_paths|nodes|execution|server|latent_preview)\b"
                       r"|\b(comfy\.|folder_paths)", re.M)


def test_imports_without_cuda():
    assert not torch.cuda.is_available()
    assert callable(pascals_layer.patch) and callable(pascals_layer.release) and callable(pascals_layer.is_supported)


def test_is_supported_false_cleanly():
    assert pascals_layer.is_supported() is False
    ok, why = pascals_layer.support_status()
    assert ok is False and "CUDA" in why


def test_patch_refuses_cleanly():
    m = torch.nn.Sequential(torch.nn.Linear(64, 128))
    assert pascals_layer.patch(m, strict=False) is None
    try:
        pascals_layer.patch(m)
    except RuntimeError as e:
        assert "Pascal's Layer" in str(e)
    else:
        raise AssertionError("patch() should refuse on an unsupported device")
    assert "forward" not in m.__dict__ and "forward" not in m[0].__dict__   # model untouched
    pascals_layer.release()   # no-op, must not raise


def test_no_framework_modules_loaded():
    bad = [k for k in sys.modules if k == "folder_paths" or k == "comfy" or k.startswith("comfy.")]
    assert not bad, bad


def test_no_comfy_imports_in_source():
    pkg = ROOT / "pascals_layer"
    hits = []
    for f in sorted(pkg.rglob("*.py")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if FORBIDDEN.search(line):
                hits.append("%s:%d: %s" % (f.relative_to(ROOT), i, line.strip()))
    assert not hits, "\n".join(hits)


def test_cache_dir_env(tmp_path=None):
    d = str(tmp_path or (ROOT / "tests" / "_cache_probe"))
    old = os.environ.get("PASCALS_LAYER_CACHE")
    os.environ["PASCALS_LAYER_CACHE"] = d
    try:
        assert pascals_layer.cache_dir() == os.path.abspath(d)
    finally:
        if old is None:
            os.environ.pop("PASCALS_LAYER_CACHE")
        else:
            os.environ["PASCALS_LAYER_CACHE"] = old
    assert "comfy" not in pascals_layer.cache_dir()


def test_eligibility_diffusers_and_ldm_names():
    from pascals_layer.store import eligible_linears, eligible_convs
    L = lambda: torch.nn.Linear(640, 640)

    def tree(names):
        root = torch.nn.Module()
        for n in names:
            parent = root
            parts = n.split(".")
            for p in parts[:-1]:
                if not hasattr(parent, p):
                    parent.add_module(p, torch.nn.Module())
                parent = getattr(parent, p)
            parent.add_module(parts[-1], torch.nn.Conv2d(640, 640, 3, padding=1) if "conv" in parts[-1] else L())
        return root
    d = tree(["down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
              "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k",   # cross k/v: stock path
              "mid_block.attentions.0.proj_in", "up_blocks.0.attentions.1.proj_out",
              "time_embedding.linear_1",                                       # outside blocks
              "down_blocks.1.resnets.0.conv1", "conv_in"])
    names = [n for n, _ in eligible_linears(d, ["proj_out"])]
    assert names == ["down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q", "mid_block.attentions.0.proj_in"], names
    assert [n for n, _ in eligible_convs(d)] == ["down_blocks.1.resnets.0.conv1"]
    ldm = tree(["input_blocks.4.1.transformer_blocks.0.attn1.to_q", "middle_block.1.proj_in", "input_blocks.0.0_conv"])
    assert len(eligible_linears(ldm)) == 2
    # diffusers DiT names (Wan 2.x): top-level blocks.N.; cross k/v only with cross_kv=True
    wan = tree(["blocks.0.attn1.to_q", "blocks.12.attn2.to_k", "blocks.3.ffn.net.2",
                "condition_embedder.time_proj", "proj_out"])
    assert [n for n, _ in eligible_linears(wan)] == ["blocks.0.attn1.to_q", "blocks.3.ffn.net.2"]
    assert [n for n, _ in eligible_linears(wan, cross_kv=True)] == ["blocks.0.attn1.to_q", "blocks.12.attn2.to_k",
                                                                  "blocks.3.ffn.net.2"]


def test_sdpa_hook_passthrough_on_cpu():
    from pascals_layer import attn
    F = torch.nn.functional
    orig = F.scaled_dot_product_attention
    q = torch.randn(1, 2, 8, 64); k = torch.randn(1, 2, 8, 64); v = torch.randn(1, 2, 8, 64)
    ref = orig(q, k, v)
    attn.hook_sdpa()
    try:
        assert F.scaled_dot_product_attention is not orig
        assert torch.allclose(F.scaled_dot_product_attention(q, k, v), ref)   # no active state / CPU -> original
    finally:
        attn.unhook_sdpa()
    assert F.scaled_dot_product_attention is orig


def test_collapse_padding_is_exact():
    """Trailing identical key/value rows (zero-padded text context) fold into one key + log(count) bias, exactly."""
    from pascals_layer import attn, engine
    F = torch.nn.functional
    torch.manual_seed(0)
    B, H, Nq, Nk, D = 2, 3, 16, 96, 64
    q = torch.randn(B, H, Nq, D); k = torch.randn(B, H, Nk, D); v = torch.randn(B, H, Nk, D)
    nreal = [7, 31]                                     # different prompt lengths in the batch (CFG pairs)
    for b, n in enumerate(nreal):
        k[b, :, n:] = k[b, :, -1:]; v[b, :, n:] = v[b, :, -1:]
    k[1, :, 20] *= 1.0                                   # (row 20 of batch 1 is real: must be kept for both)
    c = attn.collapse_padding(k, v, min_fold=8)
    assert c is not None
    k2, v2, bias, count = c
    assert k2.shape[2] == max(nreal) + 1 and count == Nk - max(nreal) and bias.shape == (1, 1, 1, max(nreal) + 1)
    ref = F.scaled_dot_product_attention(q, k, v)
    out = F.scaled_dot_product_attention(q, k2, v2, attn_mask=bias)
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()
    assert attn.collapse_padding(k, v, min_fold=Nk) is None          # not enough to fold -> untouched
    assert attn.collapse_padding(torch.randn(1, 1, 64, D), torch.randn(1, 1, 64, D)) is None   # no padding
    # through the hook: an active state with collapse_pad on routes cross-attention calls (Nk != Nq) to the folded call
    st = engine.State(device="cpu"); st.attn_on = False; st.collapse_pad = True
    attn.hook_sdpa(); engine._ACTIVE = st
    try:
        n0 = attn.ATTN_STATS["collapsed"]
        hooked = F.scaled_dot_product_attention(q, k, v)
        assert attn.ATTN_STATS["collapsed"] == n0 + 1 and torch.allclose(hooked, ref, atol=1e-5)
        F.scaled_dot_product_attention(q, q, q)                     # self-attention: never touched
        assert attn.ATTN_STATS["collapsed"] == n0 + 1
    finally:
        engine._ACTIVE = None; attn.unhook_sdpa()


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as e:
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
