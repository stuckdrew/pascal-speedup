# ComfyUI-PascalsLayer: int8 DP4A SDXL for Pascal GPUs (GTX 10xx, P40, P102; sm_61)

Pascal has no tensor cores and its fp16 rate is very low, but it does have `dp4a`: four int8 multiply-adds into an
int32 per instruction, about 4x the fp32 FMA rate. Pascal's Layer runs the SDXL UNet's heavy math on dp4a.

Measured on a GTX 1050 Ti 4 GB laptop at SDXL 1024x1024, with about 2 GB of VRAM free (see ../RESULTS.md):

- **DMD2 4-step, TAESD decode: 22.2 s -> 7.3 s per image** (6.5 s with `int8_convs`).
- **20-step cfg 5 (dpmpp_2m): 219 s -> 81 s with the full VAE, 204 s -> 67 s with TAESD.**

## Nodes

| node | what it does |
|---|---|
| **Pascal's Layer (DP4A int8 UNet)** (`PascalsLayer`) | Patches a MODEL. Put it **after** your LoRA loaders, right before the sampler. |
| **Pascal's Layer: Fast Decode (TAESD, no UNet unload)** (`PascalsLayerFastDecode`) | Use it in place of VAE Decode when the VAE is `taesdxl`. Stock VAE Decode budgets about 9 GB for TAESDXL at 1024, so on a small card it unloads the whole UNet before every decode and reloads it for the next image. That costs about 1.5 s per image. |
| **Pascal's Layer: Release VRAM (after sampling)** (`PascalsLayerReleaseVRAM`) | Drops the store's GPU-resident int8 layers (optionally the host store and all loaded models). |

## What runs in int8

| part | how |
|---|---|
| UNet Linear layers (attn q/k/v/out, feed-forward, proj_in/out) | **int8 weight store**: the weights are quantized **once** at patch time, per output channel, with LoRA patches applied. They live in page-locked host RAM, and each step a side CUDA stream copies them to the GPU in call order, 3 layers ahead of use, into a 6-slot ring. As many leading layers as fit after the measured activation peak stay resident. Activations are quantized per token in a fused kernel. The GEMM is a 128x128-tile DP4A kernel with register double buffering, 16-byte loads and a float4 epilogue (up to 9.0 TOPS). |
| Attention (head_dim 64, no mask) | A fused flash-style DP4A kernel. Q and K are int8 per token and head, with K smoothed by its token mean. Softmax runs online in fp32. P is uint8 and V is int8 per channel (`dp4a.u32.s32`). Shared memory is swizzled and the K/V panels are double-buffered (4.5 TOPS-eq). |
| ResBlock convs (option `int8_convs`, **off** by default) | im2col + DP4A GEMM at 1/2 and 1/4 resolution, with weights pre-quantized in the store, and an implicit-GEMM kernel at full resolution. It brings the time from 7.3 to 6.5 s per image and adds measurable drift (see RESULTS.md). |
| conv_in/out, cross-attn k/v (77 tokens), time embeddings, norms | stock path |

ComfyUI never loads or casts the stored Linear weights. On the patched clone they are swapped for empty placeholders
through ComfyUI's object patches, which are restored when the model is unpatched. The model's other users are untouched.

## Options

- `int8_weights`: `store` (default) as described above. `legacy` re-quantizes from ComfyUI's cast weight on every step (the v1 behaviour).
- `weight_source` (store): `auto` (default). If ComfyUI loaded the UNet as fp8, this re-reads the checkpoint file and quantizes from its original fp16 weights, which is closer to fp16 than fp8 is. The file path is remembered by a small hook on ComfyUI's checkpoint/UNet loaders. `loaded` uses whatever ComfyUI loaded. You can also pick a file explicitly.
- `vram_headroom_mb` (default 256): the VRAM kept free beyond the activation peak when choosing which layers stay resident.
- `int8_attention` / `attention_pv` (`int8` or `fp32`), `int8_linear`, `int8_convs`, `keep_fp32_patterns` (layer names to keep on the stock path).
- Env `PL_ATTN_ROWS`: force an attention kernel (2 = v2, 3 = v3 4-warp, 4/8 = v1). Default: v3 for self-attention, v2 for 77-token cross-attention.

## Install

This folder is the thin ComfyUI glue (it imports comfy.*, GPL-3, and is not part of the `pascals_layer` core or its
wheel). It imports the core with `import pascals_layer`; from a source checkout it falls back to `../..`.

```
cd <ComfyUI>/custom_nodes
git clone https://github.com/stuckdrew/ComfyUI-PascalSpeedup pascals-layer
```

The repo root has a small `__init__.py` that loads this folder, so a plain clone (or ComfyUI-Manager's "install via git URL")
is enough. You don't need to pip-install anything.

The first use compiles the CUDA kernels with torch cpp_extension (nvcc and ninja required, a few minutes, cached in
`$PASCALS_LAYER_CACHE`, default `~/.cache/pascals-layer`). Workflow: Checkpoint -> (LoRAs) -> **Pascal's Layer** ->
KSampler -> **Fast Decode** (VAE Loader `taesdxl`), or the normal VAE Decode (Tiled) for full quality. Add
**Release VRAM** after sampling when other jobs share the GPU (unload_models=true before a plain job on the same checkpoint).

Costs: the int8 store keeps about 2.3 GB of page-locked host RAM per patched SDXL model (one model is cached). Building it
takes about 8 s. It is rebuilt when the LoRA stack changes.

## Credits

- The int8 GEMM was compared against zxcchel's MIT-licensed `__dp4a` GEMM from **forge-pascal-int8-speedup**
  and against cuBLAS int8 (`cublasGemmEx` CUDA_R_8I). Ours was faster end-to-end
  on every SDXL shape, so it is the one in use. That kernel is not included here.
- The attention design follows SageAttention's ideas (K smoothing, int8 QK, low-bit PV), adapted to dp4a without tensor cores.
- TAESDXL: madebyollin/taesd (MIT).
