"""Int8 weight store (step 3b): the UNet's DP4A Linear weights are quantized ONCE (LoRA patches applied) to int8 +
per-output-channel fp32 scales and kept in page-locked host RAM. The host no longer needs the original weights on
the GPU at all (the caller swaps them for empty placeholders and restores them on release).

Per step, each layer's int8 weight is streamed to the GPU on a side stream into a small ring of slots, D layers ahead
of use, in the call order recorded on the first UNet call. On SDXL every Linear does >= ~3x more DP4A time than its
PCIe copy takes, so the stream hides behind compute and only ~50 MB of VRAM is used for Linear weights.
If VRAM allows, the first layers in call order stay resident instead (gpu_resident_mb) to cut PCIe traffic.
"""
import re, logging, time
import torch

from .engine import BLOCK_RE as _BLOCK, FP32_CONVS, CROSS_KV_RE, matches_any, get_ext

log = logging.getLogger("pascals_layer")


def _dequant(t):
    """A quantized-loader tensor (e.g. ComfyUI-GGUF's GGMLTensor) holds packed quantized bytes, not real floats;
    plain .float() on it reinterprets those bytes as garbage numbers (the Flux.2/Klein pure-noise bug, 2026-11-06).
    Such wrapper tensors are recognisable by a `tensor_type` attribute (GGUF's quant-format marker) with no fixed
    name for the owning package, so find its *already-imported* module via the tensor's own class and borrow the
    `dequantize_tensor` function it defined (keeps this core module loader-agnostic: no hard import of GGUF/comfy).
    Ordinary tensors (no `tensor_type`) pass through untouched."""
    if not hasattr(t, "tensor_type"):
        return t
    import sys
    mod = sys.modules.get(type(t).__module__)
    fn = getattr(mod, "dequantize_tensor", None)
    if fn is None:
        log.warning("Pascal's Layer: %s looks quantized (has tensor_type) but no dequantize_tensor was found in "
                    "%s; quantizing its raw bytes as-is (will be garbage)", type(t), type(t).__module__)
        return t
    return fn(t, torch.float32)


def eligible_convs(dm, keep=()):
    """ResBlock/down/upsampler convs the int8 conv path can take (conv_in / conv_out stay fp32)."""
    out = []
    for name, m in dm.named_modules():
        if not isinstance(m, torch.nn.Conv2d):
            continue
        k = m.kernel_size
        if not (k in ((1, 1), (3, 3)) and m.groups == 1 and m.dilation == (1, 1) and m.padding == (k[0] // 2, k[1] // 2)
                and m.padding_mode == "zeros" and m.stride in ((1, 1), (2, 2)) and m.in_channels % 64 == 0):
            continue
        if name in FP32_CONVS or not _BLOCK.match(name):
            continue
        if matches_any(name, keep):
            continue
        out.append((name, m))
    return out


def _conv_rows(w):
    N, C, KH, KW = w.shape
    w2 = w.permute(0, 2, 3, 1).reshape(N, KH * KW * C)
    Np = (N + 127) // 128 * 128
    if Np != N:
        w2 = torch.nn.functional.pad(w2, (0, 0, 0, Np - N))
    return w2.contiguous()


def eligible_linears(dm, keep=(), cross_kv=False):
    out = []
    for name, m in dm.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        if not (m.in_features % 64 == 0 and m.out_features % 128 == 0) or not _BLOCK.match(name):
            continue
        if CROSS_KV_RE.search(name) and not cross_kv:
            continue  # M = 77 text tokens (SD/SDXL): stays on the stock path unless cross_kv=True
        if matches_any(name, keep):
            continue
        out.append((name, m))
    return out


class Int8Store:
    def __init__(self, depth=3, slots=6, device="cuda"):
        self.device = torch.device(device)
        self.ent = {}          # id(module) -> dict(name, N, K, off, ws(gpu), b(gpu|None), res(gpu int8|None))
        self.host = None       # one flat int8 CPU tensor, cudaHostRegister'ed
        self.registered = False
        self.order = []        # module ids in call order (one UNet call)
        self.pos = {}
        self.tracing = True
        self.trace = []
        self.depth, self.S = depth, slots
        self.slots = None
        self.slot_g = None     # which global call index each slot holds
        self.ready = None
        self.free = None
        self.g = 0             # global call counter (position in the repeating order)
        self.issued = -1       # highest global index whose copy is issued
        self.cs = None
        self.stats = {"hit": 0, "miss": 0, "resident": 0, "stream_mb_per_call": 0.0}
        self.key = None

    # ------------------------------------------------------------------ build
    def build(self, mods, convs=(), source=None, weight_fn=None, host_pin=True):
        """mods: (name, Linear) pairs (the caller replaces their weights by placeholders afterwards); convs: (name,
        Conv2d) pairs whose int8 im2col-path weights are also kept here (the module keeps its real weight for the
        other paths).
        source: optional .safetensors path to quantize from instead of the module weights (e.g. the checkpoint's
          original fp16 weights when the model was loaded as fp8). Keys are matched as <prefix><name>.weight with the
          prefix detected from the file.
        weight_fn(name, kind, tensor) -> tensor: optional hook applied to each fp32 weight ("weight") / bias ("bias")
          on the GPU before quantization, e.g. to apply un-fused LoRA deltas. Default: identity."""
        t0 = time.time()
        dev = self.device
        def _rows(m):
            return ((m.out_channels + 127) // 128 * 128) * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        mods = list(mods) + list(convs)
        total = sum(m.in_features * m.out_features if isinstance(m, torch.nn.Linear) else _rows(m) for _, m in mods)
        self.host = torch.empty(total, dtype=torch.int8)
        ext = get_ext(dev)
        off = 0
        src, skeys, pref, self.from_source = None, set(), None, 0
        if source and mods:
            # one file or a list of shards (e.g. diffusers' sharded transformer); key -> open handle
            from safetensors import safe_open
            src = {}
            for f in ([source] if isinstance(source, str) else list(source)):
                fh = safe_open(f, framework="pt", device="cpu")
                for k in fh.keys():
                    src[k] = fh
            skeys = set(src)
            probe = mods[0][0] + ".weight"
            pref = next((p for p in ("model.diffusion_model.", "diffusion_model.", "unet.", "") if p + probe in skeys), None)
            if pref is None:
                log.warning("Pascal's Layer: %s has no key matching %s; quantizing from the loaded weights", source, probe)
                src = None
        def _orig(name, what, cur):
            k = "%s%s.%s" % (pref, name, what) if src is not None else None
            if k is not None and k in skeys:
                t = src[k].get_tensor(k)
                if tuple(t.shape) == tuple(cur.shape):
                    self.from_source += what == "weight"
                    return t.to(dev).float()
            return _dequant(cur.detach()).to(dev).float()
        for name, m in mods:
            w = _orig(name, "weight", m.weight)
            if weight_fn is not None:
                w = weight_fn(name, "weight", w)
            if isinstance(m, torch.nn.Conv2d):
                w = _conv_rows(w)
            wq, ws = ext.quant(w.contiguous())
            b = None
            if m.bias is not None:
                b = _orig(name, "bias", m.bias)
                if weight_fn is not None:
                    b = weight_fn(name, "bias", b)
                b = b.contiguous()
            N, K = wq.shape
            self.host[off:off + N * K].copy_(wq.view(-1).cpu())
            self.ent[id(m)] = {"name": name, "N": N, "K": K, "off": off, "ws": ws.contiguous(), "b": b, "res": None}
            off += N * K
            del w, wq
        self._finish(host_pin)
        log.info("Pascal's Layer: int8 store %d layers (%d from the source file's weights), %.0f MB host (%s), built in %.1fs",
                 len(self.ent), self.from_source, total / 2**20, "pinned" if self.registered else "pageable", time.time() - t0)
        self.stats["from_source"] = self.from_source
        return total

    def _finish(self, host_pin=True):
        dev = self.device
        if host_pin:
            try:
                r = torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), self.host.numel(), 0)
                self.registered = (int(r) == 0) if not isinstance(r, tuple) else int(r[0]) == 0
            except Exception as e:
                log.warning("Pascal's Layer: cudaHostRegister failed (%s); streaming from pageable RAM", e)
        maxb = max(e["N"] * e["K"] for e in self.ent.values())
        self.slots = [torch.empty(maxb, dtype=torch.int8, device=dev) for _ in range(self.S)]
        self.slot_g = [-1] * self.S
        self.ready = [None] * self.S
        self.free = [None] * self.S
        self.cs = torch.cuda.Stream(device=dev)

    # ------------------------------------------------------------------ disk cache
    def save(self, path):
        """Write the built store (int8 rows + per-channel scales + biases, by layer name) to `path` (torch.save)."""
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        t0 = time.time()
        meta = [{"name": e["name"], "N": e["N"], "K": e["K"], "off": e["off"], "ws": e["ws"].cpu(),
                 "b": None if e["b"] is None else e["b"].cpu()} for e in self.ent.values()]
        tmp = path + ".tmp"
        torch.save({"version": 1, "host": self.host, "ent": meta}, tmp)
        os.replace(tmp, path)
        log.info("Pascal's Layer: store saved to %s in %.1fs", path, time.time() - t0)

    def load(self, path, mods, host_pin=True):
        """Load a store saved by save() for these (name, module) pairs instead of build(). -> True, or False if the
        file doesn't match (layer names / shapes), in which case nothing is changed."""
        t0 = time.time()
        d = torch.load(path, mmap=True, weights_only=True)
        by = {e["name"]: e for e in d["ent"]}
        mods = list(mods)
        for name, m in mods:
            e = by.get(name)
            if e is None or (isinstance(m, torch.nn.Linear) and (e["N"], e["K"]) != (m.out_features, m.in_features)):
                log.warning("Pascal's Layer: store cache %s does not match the model (%s); rebuilding", path, name)
                return False
        src = d["host"]
        self.host = torch.empty(src.numel(), dtype=torch.int8)
        step = 256 << 20
        for i in range(0, src.numel(), step):        # chunked: the mmapped file stays page cache, not a 2nd copy
            self.host[i:i + step].copy_(src[i:i + step])
        dev = self.device
        for name, m in mods:
            e = by[name]
            self.ent[id(m)] = {"name": name, "N": e["N"], "K": e["K"], "off": e["off"], "ws": e["ws"].to(dev),
                               "b": None if e["b"] is None else e["b"].to(dev), "res": None}
        del d, src
        self.from_source = 0
        self._finish(host_pin)
        log.info("Pascal's Layer: int8 store %d layers loaded from %s (%.0f MB, %s) in %.1fs", len(self.ent), path,
                 self.host.numel() / 2**20, "pinned" if self.registered else "pageable", time.time() - t0)
        return True

    def release(self):
        if self.registered:
            try:
                torch.cuda.cudart().cudaHostUnregister(self.host.data_ptr())
            except Exception:
                pass
        self.registered = False
        self.host = None; self.slots = None; self.ent.clear(); self.cs = None
        self.order, self.order_stream, self.pos = [], [], {}

    def drop_resident(self):
        """Free the GPU-resident int8 layers (keep the pinned host copy); everything streams until the next re-trace.
        -> bytes freed."""
        freed = 0
        for e in self.ent.values():
            if e.get("res") is not None:
                freed += e["res"].numel()
                e["res"] = None
        if self.order:
            self.make_resident(0)
        return freed

    def make_resident(self, budget_bytes):
        """Keep the first layers (call order) on the GPU; the stream ring then only carries the rest."""
        used = 0
        for mid in self.order:
            e = self.ent[mid]
            nb = e["N"] * e["K"]
            if used + nb > budget_bytes:
                break
            e["res"] = self.host[e["off"]:e["off"] + nb].view(e["N"], e["K"]).to(self.device)
            used += nb
        self.order_stream = [mid for mid in self.order if self.ent[mid]["res"] is None]
        self.pos = {mid: i for i, mid in enumerate(self.order_stream)}
        self.stats["resident"] = sum(1 for e in self.ent.values() if e["res"] is not None)
        self.stats["stream_mb_per_call"] = round(sum(self.ent[m]["N"] * self.ent[m]["K"] for m in self.order_stream) / 2**20, 1)
        self.g = 0; self.issued = -1
        return used

    # ------------------------------------------------------------------ per call
    def begin_call(self):
        if self.tracing:
            self.trace = []

    def end_call(self, resident_budget):
        if self.tracing and self.trace:
            seen, order = set(), []
            for mid in self.trace:
                if mid not in seen:
                    seen.add(mid); order.append(mid)
            self.order = order
            self.tracing = False
            self.make_resident(resident_budget)

    def _issue(self, g):
        L = len(self.order_stream)
        mid = self.order_stream[g % L]
        e = self.ent[mid]
        s = g % self.S
        nb = e["N"] * e["K"]
        with torch.cuda.stream(self.cs):
            if self.free[s] is not None:
                self.cs.wait_event(self.free[s])
            self.slots[s][:nb].copy_(self.host[e["off"]:e["off"] + nb], non_blocking=True)
            ev = torch.cuda.Event(); ev.record(self.cs)
        self.ready[s] = ev; self.slot_g[s] = g

    def get(self, m):
        """-> (wq [N,K] int8 on GPU, ws, bias, slot or None). Call done(slot) after the GEMM is enqueued."""
        e = self.ent[id(m)]
        if e["res"] is not None:
            return e["res"], e["ws"], e["b"], None
        nb = e["N"] * e["K"]
        if self.tracing:
            self.trace.append(id(m))
            w = self.host[e["off"]:e["off"] + nb].view(e["N"], e["K"]).to(self.device, non_blocking=True)
            return w, e["ws"], e["b"], None
        L = len(self.order_stream)
        p = self.pos.get(id(m))
        if p is None:
            w = self.host[e["off"]:e["off"] + nb].view(e["N"], e["K"]).to(self.device)
            return w, e["ws"], e["b"], None
        if self.g % L != p:
            # out of order (other UNet call pattern): resync the cursor to this layer, drop in-flight prefetches
            self.stats["miss"] += 1
            self.g = (self.g // L + 1) * L + p if self.g % L > p else (self.g // L) * L + p
            self.issued = self.g - 1
        else:
            self.stats["hit"] += 1
        g = self.g
        while self.issued < g + self.depth:
            self.issued += 1
            self._issue(self.issued)
        s = g % self.S
        torch.cuda.current_stream().wait_event(self.ready[s])
        self.g += 1
        return self.slots[s][:nb].view(e["N"], e["K"]), e["ws"], e["b"], s

    def done(self, s):
        if s is None:
            return
        ev = torch.cuda.Event(); ev.record(torch.cuda.current_stream())
        self.free[s] = ev
