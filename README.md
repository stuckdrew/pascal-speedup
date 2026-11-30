<p align="center"><img src="docs/banner.svg" alt="gpu-unlock-max: SDXL 1024 on a GTX 1050 Ti, 22.2 s to 7.3 s per image" width="100%"></p>

# gpu-unlock-max

*Powered by **Pascal's Layer**, our int8 DP4A engine for Pascal GPUs.*

## Your GTX 10-series runs image AI on the slow path. This moves it to the fast one.

![version](https://img.shields.io/badge/version-0.1.0-555) ![GeForce](https://img.shields.io/badge/GeForce-GTX%2010%20%7C%20P102%20%7C%20P40-228be6) ![platform](https://img.shields.io/badge/platform-Linux-blue) ![host](https://img.shields.io/badge/ComfyUI-node-orange)

**3.0x faster SDXL (DMD2 4-step) · 3.1x faster SDXL 20-step · int8 weights quantized once and streamed from host RAM · fits in ~2 GB of free VRAM**

[Supported GPUs](#supported-gpus) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Install](#install) · [FAQ](#faq)

---

Pascal GeForce cards run FP16 at **1/64 speed** because the consumer chips have almost no FP16 hardware, and they have
no tensor cores. That limit is in the silicon, so no driver, patch or kernel module can lift it. Most diffusion
software still runs Pascal through FP16/FP32 paths built for newer cards, which is the slow lane.

Pascal does have one full-speed AI instruction: **`dp4a`**, a 4-way int8 dot product NVIDIA added for inference in
2016. gpu-unlock-max uses Pascal's Layer to swap the UNet's Linear layers and attention for hand-written DP4A kernels, keep an int8 copy of the
weights in pinned host RAM, and stream it to the card on a side stream. You don't need a patched driver, a VBIOS flash
or a retrained model.

## Supported GPUs

| Generation | Cards | Status |
|---|---|---|
| **Pascal** (sm_61) | GTX 1050, 1050 Ti, 1060, 1070, 1080, 1080 Ti, Titan Xp, Tesla P4, P40, P102-100, P104-100 | GTX 1050 Ti measured end to end. Other sm_61 cards use the same kernels (compile-checked) but have no runs yet |
| **Volta** (sm_70) | Titan V, V100 | Builds, but not recommended: Volta has FP16 tensor cores, which beat DP4A |
| Pascal GP100 (sm_60) | P100 | Not supported (no `dp4a`) |
| Turing and newer (RTX 20+) | | Not supported. Int8 tensor cores beat DP4A (see the Kaggle T4 bench) |

## Benchmarks

All numbers are **measured** on a GTX 1050 Ti 4 GB laptop running SDXL 1024x1024 with about 2.1 GB of VRAM free. Stock is ComfyUI with fp8
weights and fp32 compute. Wall time runs from sampler start to decoded image. Full method: [RESULTS.md](RESULTS.md).

| lane | decode | stock (s) | gpu-unlock-max (s) | speedup |
|---|---|---|---|---|
| DMD2 4-step | TAESD | 22.17 | **7.33** | 3.0x |
| DMD2 4-step + `int8_convs` | TAESD | 22.17 | **6.54** | 3.4x |
| DMD2 4-step | full VAE (tiled) | 34.73 | **21.59** | 1.6x |
| 20-step dpmpp_2m, cfg 5 | TAESD | 203.94 | **66.69** | 3.1x |
| 20-step dpmpp_2m, cfg 5 | full VAE | 218.74 | **80.72** | 2.7x |

Kernels: the int8 GEMM reaches **6.4-9.0 TOPS** (of ~11.3 nominal DP4A peak), and DP4A attention reaches **4.7 TOPS-eq**.
The GEMM beats cuBLAS int8 once its int32→fp32 dequant is counted.

Quality: on a deterministic 1-step latent check against an fp16 reference, the relative error is **0.351 / 0.406**,
against 0.354 / 0.372 for stock fp8. The error mostly comes from stock fp8 storage, which is already there before
Pascal's Layer runs. `int8_convs` adds a little drift, so it is off by default.

## How it works

1. **Quantize once.** Linear weights go to int8 with per-channel scales from the fp16 checkpoint and are cached on disk.
2. **Stream, don't hold.** The int8 store sits in pinned host RAM, and a ring-prefetch side stream feeds each layer just before it runs. The first layers stay resident.
3. **DP4A GEMM.** It uses 16-byte loads, register double buffering and a fused fp32 epilogue, so no separate dequant pass is needed.
4. **DP4A attention.** It uses swizzled K/V shared memory and double-buffered panels, with a v3 kernel for self-attention and v2 for cross-attention.
5. **Fast Decode node.** Stock decode unloads the UNet before every TAESD decode. This node skips that and saves about 1.5 s per image.

## Install

Needs Linux, an sm_61 card (GTX 10xx / P102 / P40), PyTorch 2.1-2.14 with CUDA (2.15 drops Pascal), and `nvcc` +
`ninja` on the first run, which JIT-builds the kernels (a few minutes, cached in `~/.cache/pascals-layer`).

**ComfyUI:**

```
cd ComfyUI/custom_nodes
git clone https://github.com/stuckdrew/ComfyUI-PascalSpeedup pascals-layer
```

Workflow: Checkpoint -> (LoRAs) -> **Pascal's Layer** -> KSampler -> **Fast Decode** (TAESDXL), or the normal VAE Decode
(Tiled) for full quality. Node options are listed in [adapters/comfyui/README.md](adapters/comfyui/README.md).

**Python / diffusers:**

```
pip install -e ".[diffusers]"
```

```python
import pascals_layer
if pascals_layer.is_supported():                  # sm_61 / sm_70 check, never raises
    pascals_layer.patch(pipe.unet, skip=["proj_out"], device="cuda")
    image = pipe(prompt).images[0]
    pascals_layer.release()                       # original weights restored, int8 store freed
```

Full examples: `adapters/diffusers/sdxl_example.py` (SDXL + Lightning LoRA, about 8 s per 832x1216 image on the 1050 Ti) and
`adapters/diffusers/wan_example.py` (Wan 2.2 TI2V 5B video).

## FAQ

**Is this like gpu-unlock for RTX cards?** It's the Pascal version. It has the same goal, getting the speed the silicon already has, but it
works differently. gpu-unlock lifts a rate cap on tensor cores. Pascal has no cap to lift, so this project moves the math onto
the one instruction that already runs at full speed.

**Does it change my images?** Slightly. It quantizes the same way fp8 does, and the measured drift is about the
same as stock fp8.

**What's still slow?** The full VAE decode (14.5 s tiled) and the fp32 convs (0.48 s/step). See [RESULTS.md](RESULTS.md), "What's left".

## License

The core (`pascals_layer/`, the diffusers examples, tests) is **Apache-2.0** ([LICENSE](LICENSE)). The ComfyUI node pack
(`adapters/comfyui/` plus the root `__init__.py`) imports ComfyUI, so it is **GPL-3.0** ([adapters/comfyui/LICENSE](adapters/comfyui/LICENSE)).
Credits are in [NOTICE](NOTICE).

Developer notes (layout, env vars, build cache): [docs/DEVELOPERS.md](docs/DEVELOPERS.md).
