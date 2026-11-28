"""Draft mode: step-to-step reuse for DiT-style denoisers (First-Block-Cache idea).

Opt-in, approximate. On every transformer call the first block runs as usual; its residual (out - in) is compared with
the residual from the last fully computed call in the same CFG slot. If the relative L1 change is below `threshold`
the remaining blocks are skipped and their cached residual is added instead (output = block0_out + cached_rest).
Otherwise everything runs and the cache is refreshed. Timestep changes mark step boundaries; calls within one step
(cond, uncond, ...) get their own slots and their own caches.

Method: First Block Cache, published in chengzeyi/ParaAttention's README ("Our Dynamic Caching"; that repo carries a
custom non-permissive license, so NO code from it is used here) and ported into diffusers as FirstBlockCacheConfig
(Apache-2.0, threshold-only). Reimplemented here from the published idea so the core stays framework-free: plain
forward wrappers on the block modules, no diffusers hook registry; adds warmup / last-N / max consecutive skips and
per-CFG-slot caches. Related: TeaCache (Apache-2.0, needs per-model polynomial coefficients), MagCache (Apache-2.0,
needs a per-model/scheduler calibration run). Neither calibration is needed here.

    dc = pascals_layer.draft_cache(transformer, threshold=0.1, warmup_steps=2, last_steps=1, num_steps=20)
    ... run the pipeline (one or more clips; dc.reset() between clips, or rely on auto-reset) ...
    print(dc.stats()); dc.release()

threshold=0 never skips and leaves the numerics untouched (same ops, same order). Composes with patch(): the int8
store keeps the first layers in call order resident, i.e. exactly block 0, so skipped steps stream no weights.
"""
import logging

import torch

log = logging.getLogger("pascals_layer")

_BLOCK_ATTRS = ("blocks", "transformer_blocks", "layers", "single_transformer_blocks")


def _find_blocks(model):
    for a in _BLOCK_ATTRS:
        b = getattr(model, a, None)
        if isinstance(b, (torch.nn.ModuleList, torch.nn.Sequential)) and len(b) >= 2:
            return list(b)
    raise ValueError("draft_cache: pass blocks=[...] (a sequential residual block list of >= 2 modules); none of %s "
                     "found on %s" % (_BLOCK_ATTRS, type(model).__name__))


def _timestep_scalar(args, kwargs, name):
    t = kwargs.get(name)
    if t is None and len(args) > 1:
        t = args[1]
    if t is None:
        return None
    if torch.is_tensor(t):
        return float(t.reshape(-1)[0]) if t.numel() else None
    try:
        return float(t)
    except (TypeError, ValueError):
        return None


class _Slot:
    __slots__ = ("ref_first", "rest", "consec", "computed", "skipped", "dists")

    def __init__(self):
        self.ref_first = None   # first-block residual at the last fully computed call
        self.rest = None        # residual of blocks[1:] at that call
        self.consec = 0
        self.computed = 0
        self.skipped = 0
        self.dists = []


class DraftCache:
    """Handle returned by draft_cache(). .stats() / .reset() / .release()."""

    def __init__(self, model, blocks, threshold, warmup_steps, last_steps, num_steps, max_skips, timestep_arg, eps):
        if len(blocks) < 2:
            raise ValueError("draft_cache needs at least 2 blocks (block 0 is always computed)")
        self.model, self.blocks = model, blocks
        self.threshold, self.warmup_steps, self.last_steps = float(threshold), int(warmup_steps), int(last_steps)
        self.num_steps, self.max_skips, self.timestep_arg, self.eps = num_steps, max_skips, timestep_arg, eps
        self.released = False
        self._orig = []            # (block, original instance forward or None)
        self.reset()
        self._hook = model.register_forward_pre_hook(self._on_call, with_kwargs=True)
        for i, b in enumerate(blocks):
            self._orig.append((b, b.__dict__.get("forward")))
            b.forward = self._wrap(i, b)
        log.info("Pascal's Layer draft cache: %d blocks, threshold %.3g, warmup %d, last %d, num_steps %s, max_skips %s",
                 len(blocks), self.threshold, self.warmup_steps, self.last_steps, num_steps, max_skips)

    # -- bookkeeping --------------------------------------------------------------------------------------------
    def reset(self):
        """Forget everything (new clip). Called automatically when the timestep goes up again or num_steps is used up."""
        self.slots = {}
        self.step = -1
        self.slot = -1
        self.last_t = None
        self._skipping = False
        self._block0_out = None
        self._cur = None
        self.clips = getattr(self, "clips", 0)

    def _on_call(self, module, args, kwargs):
        t = _timestep_scalar(args, kwargs, self.timestep_arg)
        new_step = t is None or self.last_t is None or t != self.last_t
        if new_step:
            rollover = self.num_steps is not None and self.step + 1 >= self.num_steps
            if (self.last_t is not None and t is not None and t > self.last_t) or rollover:
                self.reset()
            self.step += 1
            self.slot = 0
            if self.step == 0:
                self.clips += 1
        else:
            self.slot += 1
        self.last_t = t
        self._cur = self.slots.setdefault(self.slot, _Slot())
        self._skipping = False

    def _may_skip(self):
        if self.threshold <= 0 or self.step < self.warmup_steps:
            return False
        if self.num_steps is not None and self.step >= self.num_steps - self.last_steps:
            return False
        s = self._cur
        if s is None or s.ref_first is None or s.rest is None:
            return False
        return self.max_skips is None or s.consec < self.max_skips

    def _decide(self, h_in, h_out):
        s = self._cur
        if s is None:                       # block called outside model.forward (no pre-hook): compute
            return False
        r0 = h_out - h_in
        if s.ref_first is not None and self.threshold > 0:
            d = ((r0 - s.ref_first).abs().mean() / s.ref_first.abs().mean().clamp_min(self.eps)).item()
            s.dists.append(round(d, 4))
            if self._may_skip() and d < self.threshold:
                s.skipped += 1; s.consec += 1
                return True
        s.computed += 1; s.consec = 0
        if self.threshold > 0:
            s.ref_first = r0
        return False

    # -- block wrappers -----------------------------------------------------------------------------------------
    def _wrap(self, i, block):
        orig = block.__dict__.get("forward")
        call = orig if orig is not None else type(block).forward.__get__(block)
        last = i == len(self.blocks) - 1
        if i == 0:
            def fwd(hidden_states, *a, **k):
                out = call(hidden_states, *a, **k)
                if not torch.is_tensor(out):
                    raise TypeError("draft_cache: block 0 must return a tensor (hidden_states)")
                self._skipping = self._decide(hidden_states, out)
                self._block0_out = out
                return out
        elif not last:
            def fwd(hidden_states, *a, **k):
                if self._skipping:
                    return hidden_states
                return call(hidden_states, *a, **k)
        else:
            def fwd(hidden_states, *a, **k):
                s = self._cur
                if self._skipping:
                    self._skipping = False
                    out = hidden_states + s.rest
                else:
                    out = call(hidden_states, *a, **k)
                    if s is not None and self.threshold > 0 and torch.is_tensor(out):
                        s.rest = out - self._block0_out
                self._block0_out = None
                return out
        return fwd

    # -- reporting / teardown -----------------------------------------------------------------------------------
    def stats(self):
        sl = {str(k): {"computed": v.computed, "skipped": v.skipped, "dist": list(v.dists)}
              for k, v in sorted(self.slots.items())}
        return {"steps": self.step + 1, "clips": self.clips, "threshold": self.threshold,
                "computed": sum(v.computed for v in self.slots.values()),
                "skipped": sum(v.skipped for v in self.slots.values()), "slots": sl}

    def summary(self):
        st = self.stats()
        n = st["computed"] + st["skipped"]
        return "draft cache: %d/%d transformer calls skipped (%.0f%%) over %d steps, threshold %.3g" % (
            st["skipped"], n, 100.0 * st["skipped"] / max(n, 1), st["steps"], self.threshold)

    def release(self):
        if self.released:
            return
        self._hook.remove()
        for b, orig in self._orig:
            if orig is None:
                b.__dict__.pop("forward", None)
            else:
                b.forward = orig
        self._orig = []
        self.slots = {}
        self._block0_out = None
        self.released = True


def draft_cache(model, threshold=0.1, warmup_steps=2, last_steps=1, num_steps=None, max_skips=3, blocks=None,
                timestep_arg="timestep", eps=1e-8):
    """Enable draft mode on `model` (a transformer whose `.blocks` are a residual chain, e.g. diffusers Wan).

    threshold: relative L1 change of block 0's residual vs the last computed call below which the rest is reused.
        0 = off (no behavior change). Wan drafts: 0.06 (careful) .. 0.1 (default) .. 0.2 (aggressive).
    warmup_steps / last_steps: always compute the first / last N denoise steps (last_steps needs num_steps).
    max_skips: at most this many consecutive reused calls per slot (None = unlimited).
    blocks: explicit block list if the model does not expose .blocks / .transformer_blocks.
    Each distinct timestep value is one step; calls inside a step (cond, uncond) get separate caches. Returns a
    DraftCache handle: .stats(), .summary(), .reset() (new clip; also automatic), .release()."""
    blocks = list(blocks) if blocks is not None else _find_blocks(model)
    return DraftCache(model, blocks, threshold, warmup_steps, last_steps, num_steps, max_skips, timestep_arg, eps)
