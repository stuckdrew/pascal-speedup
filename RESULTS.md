# Pascal's Layer: results (measured October 2026)

Hardware: GTX 1050 Ti 4 GB laptop. SDXL 1024x1024, cyberrealisticXL. Stock = ComfyUI with `--fp8_e4m3fn-unet`
(fp8 weights, fp32 compute). Every run had about **2.1 GB of VRAM free**, because another ComfyUI process was holding the rest
of the card. Host RAM was tight (about 2 GB available, swap in use).

Wall time = sampler start until the image tensor is decoded. Text encoding (about 1.6 s, once per prompt) is not
included. All numbers are measured medians from `results/e2e.jsonl` unless they are labelled otherwise.

## End to end, seconds per image (measured)

| lane | decode | stock | Pascal's Layer | speedup |
|---|---|---|---|---|
| DMD2 4-step (lcm, cfg 1) | TAESD | 22.17 (stock VAE Decode) | **7.33** (Fast Decode) | 3.0x |
| DMD2 4-step | full VAE, tiled 512 | 34.73 | **21.59** | 1.6x |
| DMD2 4-step + `int8_convs` (fast mode) | TAESD | — | **6.54** | 3.4x |
| 20-step dpmpp_2m karras, cfg 5 | TAESD | 203.94 | **66.69** | 3.1x |
| 20-step dpmpp_2m karras, cfg 5 | full VAE | 218.74 | **80.72** | 2.7x |

Per step: DMD2 stock 5.06 s, ours 1.70-1.88 s (1.49-1.66 s with int8 convs). 20-step cfg: stock 10.18 s, ours 3.31 s.
The fp16-weight reference (`ref16`, fp16 weights streamed with fp32 compute) took 6.0-8.1 s per step.

Where the DMD2 time went: stock TAESD decode measured 1.8 s. The decode itself takes 0.24 s. Stock VAE Decode budgets
about 9 GB for TAESDXL at 1024, so it unloads the UNet before every decode and reloads it afterwards. The Fast Decode node
skips that (0.27-0.45 s). The full VAE decode (14.5 s, tiled) is now the biggest single cost in the full-quality lane.

## What each step bought (DMD2 TAESD, s/image)

| step | change | result |
|---|---|---|
| baseline | stock | 22.17 |
| 3b | int8 weight store: quantize once, pinned host, ring-prefetch stream (this removed the per-step fp8 cast and requant) | 10.46 |
| fix | Fast Decode node (the stock decode was unloading and reloading the UNet) | 7.99 |
| 3 + 3c | GEMM v2 + attention v2 | 7.42 |
| 3c | attention v3 for self-attention, weights quantized from fp16 | 7.33 |
| 4 | int8 convs, im2col weights in the store (optional) | 6.54 |

## Kernels (microbench, measured)

- **Linear (step 3)**, `results/linear_bench.jsonl` and `gemm_bench.jsonl`. These are ms at SDXL shapes. cuBLAS int8 (`torch._int_mm`) has the fastest main loop, but it returns int32, and the int32->fp32 scale pass costs more than that lead once it is counted (lower bound measured). zxcchel's MIT `__dp4a` kernel was 5-40% slower than ours. **Kept ours, then tuned it (v2)**: 16-byte loads, register double buffering and a float4 epilogue. v2 is 1.14-1.38x faster than v1 and bit-identical: 4.8-7.9 -> **6.4-9.0 TOPS**. At 1024x1280x10240 it does 3.00 ms vs 3.33 ms for the cuBLAS int8 main loop.
- **Attention (step 3c)**, `results/attn_bench2.jsonl`. Kernel only, TOPS-eq at 4096 tokens with 10 heads. v1 3.5 -> v2 **4.5** (swizzled K/V smem, P written as one uint4 per thread instead of 4 scalar stores with 16-way conflicts, double-buffered K/V panels, 2 barriers per tile instead of 3) -> v3 **4.72** (4 warps, 8 rows per thread). The first v3 build ran at 3.85 because `launch_bounds(128,4)` capped its registers. Fixed with (128,3). v3 is slower on 77-token cross-attention, so the default is v3 for self-attention and v2 for cross-attention. All variants are bit-identical.
- **Step 4 int8 convs**: conv module time per step went from 0.53 to 0.45 s, and per image from 7.33 to 6.54 s. It costs quality (see below), so it is **off by default** and offered as `int8_convs`.

## Per-step breakdown now (DMD2 1024, CUDA kernel sums from the profiler, s/step, measured)

conv fp32 (cuDNN winograd) 0.48 · DP4A GEMM 0.47 · H2D weight stream 0.31 (on a side stream, mostly overlapped) ·
attention 0.19 · elementwise 0.18 · activation quant 0.13 · fp8 cast of the remaining stock layers 0.07 · fp32 GEMM
(cross-attn k/v, embeddings) 0.05 · norms 0.05. Kernel sum 1.92, wall 1.70-1.88 s/step.
Stock for comparison: Linear 3.73 (incl. fp8 cast), attention 0.64, conv 0.53.

## Quality (measured)

Few-step DMD2 is chaotic in composition. Even stock fp8 lands 16-20 dB PSNR away from the fp16-weight reference. So
there are two measures:

1. **Deterministic latent check** (`results/unet_err.jsonl`): the 1-step and 2-step DMD2 outputs, relative L2 in latent space against the fp16-weight reference (`ref16`).
   - stock fp8: 0.354 / 0.372 (seeds 11/22, 1 step)
   - Pascal's Layer: **0.351 / 0.406** (weights from fp16). Weights from the fp8 copy: 0.370 / 0.413.
   - with int8 convs: 0.393 / 0.428
   - Stock's own fp8 storage is the dominant error. Pascal's Layer adds 0 to 3 points on top of it, and int8 convs add another 2 to 4.
2. **Images** (`results/quality.jsonl`; the PNG pairs are not in the repo), PSNR / SSIM:
   - DMD2 ours vs stock: 20.7 / 0.83 and 18.5 / 0.75 (seeds 11/22). 20-step ours vs stock: 22.6 / 0.85.
   - DMD2 vs ref16: stock 19.6 / 0.79 and 16.6 / 0.70; ours 18.1 / 0.79 and 15.7 / 0.68; with int8 convs 16.6 / 0.74 and 16.9 / 0.70.
   - TAESD vs full VAE (same latent): 31-36 dB / 0.89-0.93.
   - By eye: the same scene and objects in all of them, with layout drift of the same kind that stock fp8 shows against fp16.

## What's left (biggest first)

1. The **full VAE decode** (14.5 s tiled) dominates the full-quality lane. An int8 VAE decoder, or a better tiling/VRAM plan, is the next big piece.
2. The **fp32 cuDNN convs** take 0.48 s/step. The int8 path saves 0.08-0.2 s/step but drifts. Per-pixel activation scales at full resolution, or keeping the first/last blocks in fp32, might fix that.
3. **Elementwise work and activation quant** take 0.31 s/step. The fix is to fuse the quant into the norm/GEGLU that comes before each Linear.
4. The **GEMM** is at about 7-9 TOPS of about 9.8 peak, and **attention** is at 4.7 TOPS. Shared-memory bandwidth is the attention limit now.
