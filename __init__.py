# SPDX-License-Identifier: GPL-3.0-only
# ComfyUI entry point: lets `git clone <repo> ComfyUI/custom_nodes/pascals-layer` (or ComfyUI-Manager) load the
# node pack in adapters/comfyui. The core package `pascals_layer` is Apache-2.0; see LICENSE and adapters/comfyui/LICENSE.
from .adapters.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
