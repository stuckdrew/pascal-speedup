"""Compile both CUDA extensions without touching the GPU (CUDA may be hidden) and report ptxas registers/spills.

    CUDA_VISIBLE_DEVICES= PASCALS_LAYER_CACHE=/tmp/pl-offline-cache \
    PATH=/usr/local/cuda/bin:$PATH  python tests/compile_offline.py [sm_61 sm_70]

Builds into $PASCALS_LAYER_CACHE/offline_<sub>_<arch> (the runtime build dirs are left alone), with -Xptxas -v.
Exit 1 if a build fails or a kernel spills, except the known 8-byte spill in attn_dp4a3 (D=64 v3, opt-in
PL_ATTN_ROWS=3, unchanged from standalone).
"""
import os, re, sys, time, io, contextlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from torch.utils import cpp_extension as ce
from pascals_layer import _build
from pascals_layer.kernel_src import CUDA_SRC, CPP_SRC
from pascals_layer.attn_src import ATTN_CUDA, ATTN_CPP
from pascals_layer.kernel_src_proven import CUDA_SRC as P_CUDA_SRC, CPP_SRC as P_CPP_SRC
from pascals_layer.attn_src_proven import ATTN_CUDA as P_ATTN_CUDA, ATTN_CPP as P_ATTN_CPP

EXTS = [("pascals_layer_gemm", CPP_SRC, CUDA_SRC,
         ["gemm", "gemm2", "gemm2e", "quant", "quant_pad", "im2col_quant", "conv1s"], "build"),
        ("pascals_layer_attn", ATTN_CPP, ATTN_CUDA, ["attn", "quant_heads", "quant_vt"], "build_attn"),
        # the GPU-proven sources the engine falls back to with PL_GEMM_OPT=0 / PL_ATTN_OPT=0
        ("pascals_layer_gemm_proven", P_CPP_SRC, P_CUDA_SRC, ["gemm", "gemm2", "quant", "im2col_quant", "conv1s"],
         "build_proven"),
        ("pascals_layer_attn_proven", P_ATTN_CPP, P_ATTN_CUDA, ["attn", "quant_heads", "quant_vt"], "build_attn_proven")]


def compile_one(name, cpp, cu, fns, sub, arch):
    cc = arch.replace("sm_", "")
    flag = "-gencode=arch=compute_%s,code=sm_%s" % (cc, cc)
    bd = os.path.join(_build.cache_dir(), "offline_%s_sm%s" % (sub, cc))
    os.makedirs(bd, exist_ok=True)
    _build._ninja_path()
    old = ce._get_cuda_arch_flags
    ce._get_cuda_arch_flags = lambda *a, **k: [flag]
    t0 = time.time()
    try:
        ce.load_inline("%s_off_sm%s" % (name, cc), cpp, cuda_sources=cu, functions=fns,
                       extra_cuda_cflags=["-O3", "--use_fast_math", "-Xptxas", "-v"], build_directory=bd,
                       verbose=True)
    finally:
        ce._get_cuda_arch_flags = old
    return time.time() - t0


def main():
    archs = sys.argv[1:] or ["sm_61"]
    bad = 0
    for arch in archs:
        for name, cpp, cu, fns, sub in EXTS:
            # ninja output (incl. ptxas -v) goes to the process stdout/stderr fds; capture via a temp file
            log = os.path.join(_build.cache_dir(), "offline_%s_%s.log" % (sub, arch))
            os.makedirs(os.path.dirname(log), exist_ok=True)
            sys.stdout.flush(); sys.stderr.flush()
            fd_out, fd_err = os.dup(1), os.dup(2)
            with open(log + ".tmp", "w") as f:
                os.dup2(f.fileno(), 1); os.dup2(f.fileno(), 2)
                try:
                    dt = compile_one(name, cpp, cu, fns, sub, arch); err = None
                except Exception as e:
                    dt, err = 0, e
                finally:
                    sys.stdout.flush(); sys.stderr.flush()
                    os.dup2(fd_out, 1); os.dup2(fd_err, 2)
            txt = open(log + ".tmp").read()
            if err is None and "Used " not in txt and os.path.exists(log):
                txt = open(log).read()  # extension was up to date (no recompile): report the last real build's ptxas
            else:
                os.replace(log + ".tmp", log)
            if err is not None:
                print("FAIL %s %s: %s (log %s)" % (name, arch, str(err)[:300], log)); bad += 1; continue
            # pair "Compiling entry function 'X'" with the following "Used N registers" / spill lines
            fn, rows = None, []
            for line in txt.splitlines():
                m = re.search(r"Compiling entry function '([^']+)'", line)
                if m: fn, spill = m.group(1), (0, 0)
                m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
                if m and fn: spill = (int(m.group(1)), int(m.group(2)))
                m = re.search(r"Used (\d+) registers", line)
                if m and fn:
                    rows.append((fn, int(m.group(1)), spill)); fn = None
            spills = [r for r in rows if r[2] != (0, 0)]
            known = [r for r in spills if 'attn_dp4a3' in r[0] and max(r[2]) <= 8]
            if not rows and "no work to do" not in txt:
                print("WARN %s %s: no ptxas lines (cached build? delete %s)" % (name, arch, log))
            print("ok   %s %s: %d kernels, %.0fs, max regs %d, spilling kernels %d" % (
                name, arch, len(rows), dt, max([r[1] for r in rows] or [0]), len(spills)))
            for fn_, regs, sp in spills:
                print("     SPILL %s regs=%d stores=%d loads=%d" % (fn_[:90], regs, sp[0], sp[1]))
            bad += len(spills) - len(known)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
