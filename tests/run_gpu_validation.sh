#!/usr/bin/env bash
# One GPU validation pass for the engine (attn-opt + gemm-opt on by default, draft-cache, pad collapse; standalone base).
# Run on an idle GPU (nothing else on the 1050 Ti):   bash tests/run_gpu_validation.sh
#
# Order: attn numerics -> attn edge -> attn bench -> gemm numerics -> gemm model -> gemm bench
#        -> Wan waves clip --pl-only, no draft (reference) -> same clip --draft 0.1.
# Stops at the first failing step (a numerics/edge/model failure means the rest is not worth GPU time).
# Kernels build into the one engine cache ~/.cache/pascals-layer (or $PASCALS_LAYER_CACHE); first step ~5 min if not built.
# The Wan runs reuse the int8 store cache (~/.cache/pascals-layer/stores) and umT5 embeds
# (~/.cache/pascals-layer/wan-embeds): no 80 s store build, no 142 s text encode.
# Summary: runs/engine-<stamp>/summary.json (+ per-step logs next to it).
set -u -o pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PASCALS_LAYER_CACHE="${PASCALS_LAYER_CACHE:-$HOME/.cache/pascals-layer}"
# make sure this checkout's pascals_layer is the one imported
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/usr/local/cuda/bin:$PATH"
export PL_ATTN_RESULTS=engine_attn.jsonl PL_GEMM_RESULTS=engine_gemm.jsonl
PY="${PY:-python}"   # a venv with torch + diffusers (pip install -e .[diffusers])
STAMP="$(date +%Y%m%d-%H%M)"
OUT="$ROOT/runs/engine-$STAMP"
mkdir -p "$OUT"
STEPS="$OUT/steps.jsonl"
: > "$STEPS"
WAN_ARGS=(--pl-only)   # defaults = run B (14.16 s/step): waves prompt, seed 11, 20 steps, 416x608x49, tiny VAE, --attn-skip attn2

finish() {  # $1 = overall status
    "$PY" - "$OUT" "$1" <<'EOF'
import json, sys, os, glob, subprocess
out, status = sys.argv[1], sys.argv[2]
steps = [json.loads(l) for l in open(os.path.join(out, "steps.jsonl")) if l.strip()]
s = {"status": status, "branch": subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip(),
     "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
     "env": {k: os.environ.get(k) for k in ("PASCALS_LAYER_CACHE", "PL_GEMM_OPT", "PL_ATTN_OPT", "PL_FUSE_GELU", "PL_REUSE_QUANT", "PL_ATTN_ROWS", "PL_ATTN_ROWS_128")},
     "steps": steps, "wan": {}}
for name in ("wan_ref", "wan_draft01"):
    js = os.path.join(out, name + "_timings.json")
    if os.path.exists(js):
        r = json.load(open(js))["patched"]["runs"][0]
        s["wan"][name] = {k: r.get(k) for k in ("s_per_step", "denoise_s", "decode_s", "total_s", "peak_vram_denoise_mb", "file")}
        if "draft" in r:
            d = r["draft"]; s["wan"][name]["draft"] = {k: v for k, v in d.items() if k != "slots"} if isinstance(d, dict) else d
            if isinstance(d, dict) and "slots" in d:
                s["wan"][name]["draft_slots"] = {k: {kk: v.get(kk) for kk in ("skipped", "computed")} for k, v in d["slots"].items()}
a, b = os.path.join(out, "wan_ref.latents.pt"), os.path.join(out, "wan_draft01.latents.pt")
if os.path.exists(a) and os.path.exists(b):
    import torch
    x, y = torch.load(a).float(), torch.load(b).float()
    s["wan"]["draft01_vs_ref_latent_rel_l1"] = round(((x - y).abs().mean() / x.abs().mean()).item(), 5)
    if "s_per_step" in s["wan"].get("wan_ref", {}) and s["wan"].get("wan_draft01", {}).get("s_per_step"):
        s["wan"]["draft01_speedup"] = round(s["wan"]["wan_ref"]["s_per_step"] / s["wan"]["wan_draft01"]["s_per_step"], 2)
json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
print(json.dumps(s, indent=1))
EOF
}

step() {  # step <name> <kind: numerics|bench|clip> <cmd...>
    local name="$1" kind="$2"; shift 2
    local log="$OUT/$name.log" t0=$SECONDS rc
    echo "=== $name: $*"
    "$@" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}
    # test_attn_gpu.py exits 0 on failed checks and prints "FAILED: n"; treat that as a failure too
    if [ $rc -eq 0 ] && grep -q "^FAILED:" "$log"; then rc=99; fi
    printf '{"step": "%s", "kind": "%s", "rc": %d, "seconds": %d, "log": "%s"}\n' "$name" "$kind" "$rc" $((SECONDS - t0)) "$log" >> "$STEPS"
    if [ $rc -ne 0 ]; then
        echo "!!! $name failed (rc=$rc, $kind) -- stopping. Log: $log"
        finish "failed:$name"
        exit 1
    fi
}

nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true

step attn_numerics numerics "$PY" tests/test_attn_gpu.py numerics
step attn_edge     numerics "$PY" tests/test_attn_gpu.py edge
step attn_bench    bench    "$PY" tests/test_attn_gpu.py bench
step gemm_numerics numerics "$PY" tests/test_gemm_gpu.py numerics
step gemm_model    numerics "$PY" tests/test_gemm_gpu.py model
step gemm_bench    bench    "$PY" tests/test_gemm_gpu.py bench
step wan_ref       clip     "$PY" adapters/diffusers/wan_example.py "${WAN_ARGS[@]}" \
                            --out "$OUT/wan_ref.mp4" --json "$OUT/wan_ref_timings.json"
step wan_draft01   clip     "$PY" adapters/diffusers/wan_example.py "${WAN_ARGS[@]}" --draft 0.1 \
                            --out "$OUT/wan_draft01.mp4" --json "$OUT/wan_draft01_timings.json"
finish ok
