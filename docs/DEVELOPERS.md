# Developer notes (standalone core)

int8 DP4A inference for diffusion UNets (SDXL, SD 1.5) on GPUs with `dp4a` and no useful tensor cores:
Pascal sm_61 (GTX 10xx, P40, P102) and Volta sm_70. Pure PyTorch core, no host-framework imports.

```python
import pascals_layer
if pascals_layer.is_supported():                  # sm_61 / sm_70 check, never raises
    h = pascals_layer.patch(pipe.unet, skip=["proj_out"], device="cuda")
    image = pipe(prompt).images[0]
    pascals_layer.release()                       # original weights + forwards restored, int8 store freed
```

Layout:

| path | what | shipped in the wheel |
|---|---|---|
| `pascals_layer/` | core: kernels (`kernel_src.py`, `attn_src.py`), JIT build (`_build.py`), Linear/Conv swap + GEMM/quant/conv paths (`engine.py`), int8 weight store (`store.py`), DP4A attention + SDPA hook (`attn.py`), public API (`api.py`) | yes |
| `adapters/diffusers/` | SDXL and Wan 2.2 examples on diffusers (Apache-2.0) | no |
| `adapters/comfyui/` + root `__init__.py` | ComfyUI node pack (imports comfy, GPL-3.0) | **no** |
| `tests/` | CPU-only checks (`test_cpu_sanity.py`), GPU kernel tests, `run_gpu_validation.sh` | no |
| `results/` | raw measured logs behind RESULTS.md | no |

Kernel build cache: `$PASCALS_LAYER_CACHE`, default `~/.cache/pascals-layer` (`%LOCALAPPDATA%\pascals-layer` on
Windows). Needs nvcc + ninja on first use. Optional env: `PASCALS_LAYER_STATS=1` (per-call JSON lines in the
cache dir), `PASCALS_LAYER_PROFILE=1` (per-call Linear/Conv timings), `PL_ATTN_ROWS` (force an attention kernel).

Measured numbers and the kernel design: `../RESULTS.md` and `../adapters/comfyui/README.md`.
Open items / what still needs a GPU run: `../NOTES.md`.
