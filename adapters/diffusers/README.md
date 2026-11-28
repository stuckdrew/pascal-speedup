# Pascal's Layer + diffusers

`sdxl_example.py`: SDXL txt2img / img2img / Enhance from a single-file checkpoint (+ optional LoRA, fused by hand
before patching), int8 store cached on disk with a lean load, cached prompt embeddings, TAESDXL decode (or
`--vae full`, tiled). GPU-tested 2026-10-26 on the 1050 Ti: 7.9-8.3 s per 4-step Lightning image at 832x1216,
Enhance 10.4 s; see ../../NOTES.md "SDXL standalone".
The core recognises diffusers' UNet names (`down_blocks` / `mid_block` / `up_blocks`); attention is picked up by
hooking `torch.nn.functional.scaled_dot_product_attention` during the UNet forward, which is what diffusers'
default `AttnProcessor2_0` calls.

Notes:
- Fuse LoRAs before patching (sdxl_example's `fuse_lora()`, or `pipe.load_lora_weights(...); pipe.fuse_lora()`),
  then `patch()`. Re-patch after changing LoRAs: the int8 store is a snapshot (the cache key includes the LoRA).
- `release()` puts the original weights back. Call it before running the same UNet without Pascal's Layer, or
  `h.release_vram()` to just drop the GPU-resident int8 layers between jobs.

## Wan 2.2 TI2V 5B (`wan_example.py`)

Text-to-video with Wan-AI/Wan2.2-TI2V-5B-Diffusers (Apache-2.0). Patches `pipe.transformer` with `cross_kv=True`
and `keep_originals=False`; umT5 runs on the CPU (embeddings cached), the int8 store streams the 30 blocks' Linears,
the small rest runs fp32 on the GPU, the VAE decodes tiled after the transformer steps aside. `--compare` renders
normal (bf16 storage / fp32 compute, group offload) then patched with the same seed and writes both mp4s plus a JSON
of timings. `wan_prompts.txt` is a neutral 3-prompt set (`--prompts-file wan_prompts.txt --out-dir DIR`).
Wan's attention (head_dim 128) goes through the D=128 DP4A kernel (on by default; `--no-int8-attn` for stock SDPA).
First GPU run 2026-10-25: 13.55 s/step at 416x608x49 on the 1050 Ti; see ../../NOTES.md. The patched path
loads lean (meta skeleton, store quantized from the shards) and caches the int8 store on disk (6 s reload).
