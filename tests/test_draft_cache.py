"""CPU-only test for draft mode (pascals_layer.draft_cache) on a tiny random DiT-like transformer. No GPU.

    CUDA_VISIBLE_DEVICES= python tests/test_draft_cache.py      (or python -m pytest tests/test_draft_cache.py)
"""
import os, sys, pathlib

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import pascals_layer  # noqa: E402

D, T, S = 32, 24, 6      # hidden, tokens, text tokens


class Block(torch.nn.Module):
    """Residual block with the Wan call shape: (hidden, encoder_hidden, temb, rope) -> hidden."""
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(D)
        self.ff = torch.nn.Linear(D, D)
        self.cross = torch.nn.Linear(D, D)

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        h = self.norm(hidden_states) * (1 + temb[:, None, :])
        return hidden_states + torch.tanh(self.ff(h)) + 0.1 * self.cross(encoder_hidden_states).mean(1, keepdim=True)


class TinyDiT(torch.nn.Module):
    def __init__(self, n=5):
        super().__init__()
        self.t_emb = torch.nn.Linear(1, D)
        self.blocks = torch.nn.ModuleList(Block() for _ in range(n))
        self.proj_out = torch.nn.Linear(D, D)

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        temb = torch.sin(self.t_emb(timestep.float().reshape(hidden_states.shape[0], -1)[:, :1] / 1000.0))
        for b in self.blocks:
            hidden_states = b(hidden_states, encoder_hidden_states, temb, None)
        return (self.proj_out(hidden_states),)


def run(model, steps=8, cfg=True, seed=0, fixed_input=False):
    """Fake denoise loop: descending timesteps, cond + uncond calls per step. Returns outputs per call."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, T, D, generator=g)
    pe, ne = torch.randn(1, S, D, generator=g), torch.randn(1, S, D, generator=g)
    outs = []
    ts = torch.linspace(1000, 1, steps)
    with torch.no_grad():
        for t in ts:
            tt = t.expand(1, T)                      # per-token timesteps like Wan 2.2 TI2V
            c = model(x, tt, pe)[0]
            outs.append(c)
            if cfg:
                u = model(hidden_states=x, timestep=tt, encoder_hidden_states=ne)[0]
                outs.append(u)
                x = x - 0.01 * (u + 5 * (c - u)) if not fixed_input else x
            elif not fixed_input:
                x = x - 0.01 * c
    return outs


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def test_threshold_zero_is_identity():
    torch.manual_seed(1)
    m = TinyDiT().eval()
    ref = run(m)
    dc = pascals_layer.draft_cache(m, threshold=0.0, warmup_steps=0, num_steps=8)
    out = run(m)
    st = dc.stats()
    dc.release()
    assert _same(ref, out), "threshold=0 must be bit-identical to no cache"
    assert st["skipped"] == 0 and st["computed"] == 16 and st["steps"] == 8 and set(st["slots"]) == {"0", "1"}
    assert _same(ref, run(m)), "release must restore the model"
    assert all("forward" not in b.__dict__ for b in m.blocks)


def test_skips_fire_and_reuse_is_exact_on_constant_input():
    torch.manual_seed(2)
    m = TinyDiT().eval()
    m.t_emb.weight.data.zero_(); m.t_emb.bias.data.zero_()   # constant temb: the model ignores the timestep
    # identical input every step + constant temb -> block-0 residual is identical each step (distance 0) and the
    # reused output (block0_out + (ref_out - block0_out)) equals the last computed output up to fp rounding.
    dc = pascals_layer.draft_cache(m, threshold=1e-6, warmup_steps=2, last_steps=1, num_steps=8, max_skips=None)
    out = run(m, fixed_input=True)
    st = dc.stats()
    dc.release()
    assert st["steps"] == 8
    # steps 0,1 warmup (compute), steps 2..6 skip, step 7 last (compute): 5 skipped x 2 slots
    assert st["skipped"] == 10 and st["computed"] == 6, st
    for slot in ("0", "1"):
        assert st["slots"][slot]["skipped"] == 5 and st["slots"][slot]["computed"] == 3
    assert all(d == 0.0 for d in st["slots"]["0"]["dist"]), st["slots"]["0"]["dist"]
    cond, unc = out[0::2], out[1::2]
    for k in range(2, 8):                 # reused (2..6) and recomputed last step (7) all equal the step-1 output
        assert torch.allclose(cond[k], cond[1], rtol=1e-5, atol=1e-6), (k, (cond[k] - cond[1]).abs().max())
        assert torch.allclose(unc[k], unc[1], rtol=1e-5, atol=1e-6), k
    assert not torch.equal(cond[1], unc[1])   # the two CFG slots really hold different caches


def test_max_skips_and_threshold_gate():
    torch.manual_seed(3)
    m = TinyDiT().eval()
    dc = pascals_layer.draft_cache(m, threshold=10.0, warmup_steps=1, last_steps=1, num_steps=8, max_skips=2)
    run(m, fixed_input=True)
    st = dc.stats(); dc.release()
    # eligible steps 1..6 per slot, at most 2 in a row: skip,skip,compute,skip,skip,compute -> 4 skipped, 4 computed
    assert st["slots"]["0"]["skipped"] == 4 and st["slots"]["0"]["computed"] == 4, st
    # a tiny threshold never fires on a moving input
    dc = pascals_layer.draft_cache(m, threshold=1e-6, warmup_steps=1, last_steps=1, num_steps=8)
    run(m)
    st = dc.stats(); dc.release()
    assert st["skipped"] == 0 and all(d > 1e-6 for d in st["slots"]["0"]["dist"])


def test_cfg_slots_are_independent():
    torch.manual_seed(4)
    m = TinyDiT().eval()
    dc = pascals_layer.draft_cache(m, threshold=10.0, warmup_steps=1, last_steps=0, num_steps=4, max_skips=None)
    run(m, steps=4, fixed_input=True)
    st = dc.stats(); dc.release()
    assert st["slots"]["0"]["skipped"] == 3 and st["slots"]["1"]["skipped"] == 3
    assert len(st["slots"]["0"]["dist"]) == 3 and len(st["slots"]["1"]["dist"]) == 3


def test_auto_reset_between_clips_and_no_cfg():
    torch.manual_seed(5)
    m = TinyDiT().eval()
    dc = pascals_layer.draft_cache(m, threshold=10.0, warmup_steps=1, last_steps=1, num_steps=5, max_skips=None)
    run(m, steps=5, cfg=False, fixed_input=True)
    a = dc.stats()
    run(m, steps=5, cfg=False, fixed_input=True)     # timestep goes back up -> new clip
    b = dc.stats(); dc.release()
    assert a["clips"] == 1 and a["steps"] == 5 and a["skipped"] == 3 and list(a["slots"]) == ["0"]
    assert b["clips"] == 2 and b["steps"] == 5 and b["skipped"] == 3     # per-clip stats after the reset


def test_patch_draft_kwarg_refuses_cleanly_on_cpu():
    m = TinyDiT().eval()
    assert pascals_layer.patch(m, strict=False, draft=0.1) is None
    assert all("forward" not in b.__dict__ for b in m.blocks)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as e:
                fails += 1; print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
