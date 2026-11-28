"""Pascal's Layer: int8 DP4A inference for diffusion UNets on Pascal (sm_61) and Volta (sm_70) GPUs.

    import pascals_layer
    if pascals_layer.is_supported():
        h = pascals_layer.patch(pipe.unet, skip=["proj_out"])
        ...
        pascals_layer.release()

Framework-free core: depends only on PyTorch (+ safetensors for the optional `source=` file). The CUDA kernels are
JIT-compiled on first patch() into $PASCALS_LAYER_CACHE (default ~/.cache/pascals-layer).
"""
from .api import patch, release, is_supported, support_status, Patch
from ._build import cache_dir, SUPPORTED_ARCHS
from .attn import dp4a_attention
from .draft_cache import draft_cache, DraftCache

__version__ = "0.1.0"
__all__ = ["patch", "release", "is_supported", "support_status", "Patch", "cache_dir", "SUPPORTED_ARCHS",
           "dp4a_attention", "draft_cache", "DraftCache", "__version__"]
