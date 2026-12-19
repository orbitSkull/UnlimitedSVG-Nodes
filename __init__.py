"""Unlimited SVG custom nodes for ComfyUI.

Loads the Essid/Unlimited-SVG-FP8 checkpoint (Baidu Unlimited-SVG) and converts
raster images into editable SVG with a live preview inside the node UI.
"""

from .nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
