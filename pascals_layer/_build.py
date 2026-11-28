"""Device check + CUDA kernel build (torch.utils.cpp_extension.load_inline), shared by the GEMM and attention kernels.

Nothing here touches the GPU at import time. The kernels are compiled on first use into the cache directory:
  $PASCALS_LAYER_CACHE            if set
  $XDG_CACHE_HOME/pascals-layer   else (~/.cache/pascals-layer on Linux, %LOCALAPPDATA%\\pascals-layer on Windows)
"""
import os, sys, time, shutil, logging, threading

log = logging.getLogger("pascals_layer")

# Compute capabilities with __dp4a and the kernels' tuning. sm_61: GP102/GP104/GP106/GP107 (GTX 10xx, P40, P102).
# sm_70: Volta (V100, Titan V). GP100 (sm_60) has no dp4a; newer archs have tensor cores and better paths.
SUPPORTED_ARCHS = ((6, 1), (7, 0))

_lock = threading.Lock()


def cache_dir():
    d = os.environ.get("PASCALS_LAYER_CACHE")
    if d:
        return os.path.abspath(os.path.expanduser(d))
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "pascals-layer")


def support_status(device=None):
    """-> (ok: bool, reason: str). Never raises; never builds anything."""
    try:
        import torch
    except Exception as e:  # pragma: no cover
        return False, "PyTorch not importable: %s" % e
    try:
        if not torch.cuda.is_available():
            return False, "CUDA is not available (no NVIDIA GPU visible to PyTorch, or a CPU-only PyTorch build)"
        dev = torch.device(device if device is not None else "cuda")
        if dev.type != "cuda":
            return False, "device %s is not a CUDA device" % dev
        cap = torch.cuda.get_device_capability(dev)
        name = torch.cuda.get_device_name(dev)
    except Exception as e:
        return False, "CUDA query failed: %s" % e
    if tuple(cap) not in SUPPORTED_ARCHS:
        return False, "%s is sm_%d%d; Pascal's Layer supports sm_61 (GTX 10xx / P40 / P102) and sm_70 (Volta) only" % (
            name, cap[0], cap[1])
    return True, "%s (sm_%d%d)" % (name, cap[0], cap[1])


def is_supported(device=None):
    return support_status(device)[0]


def _arch_flag(device=None):
    import torch
    cap = torch.cuda.get_device_capability(torch.device(device if device is not None else "cuda"))
    return "-gencode=arch=compute_%d%d,code=sm_%d%d" % (cap[0], cap[1], cap[0], cap[1]), "sm%d%d" % cap


def _ninja_path():
    """torch's JIT build needs ninja on PATH; pip installs it next to the interpreter, which may not be on PATH."""
    if shutil.which("ninja") is None:
        for p in (os.path.dirname(sys.executable), os.path.join(os.path.dirname(sys.executable), "Scripts")):
            if os.path.exists(os.path.join(p, "ninja")) or os.path.exists(os.path.join(p, "ninja.exe")):
                os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
                break


def build(name, cpp_src, cuda_src, functions, subdir, device=None):
    """Compile (or load from cache) one extension for the given device's arch. Raises RuntimeError if unsupported."""
    ok, why = support_status(device)
    if not ok:
        raise RuntimeError("Pascal's Layer: " + why)
    from torch.utils import cpp_extension as ce
    with _lock:
        flag, tag = _arch_flag(device)
        _ninja_path()
        bd = os.path.join(cache_dir(), subdir + "_" + tag)
        os.makedirs(bd, exist_ok=True)
        old = ce._get_cuda_arch_flags
        ce._get_cuda_arch_flags = lambda *a, **k: [flag]
        try:
            t0 = time.time()
            ext = ce.load_inline(name + "_" + tag, cpp_src, cuda_sources=cuda_src, functions=functions,
                                 extra_cuda_cflags=["-O3", "--use_fast_math"], build_directory=bd, verbose=False)
            log.info("Pascal's Layer: %s ready in %.1fs (%s)", name, time.time() - t0, bd)
        finally:
            ce._get_cuda_arch_flags = old
    return ext
