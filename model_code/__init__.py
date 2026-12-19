"""Bundled Essid/Unlimited-SVG-FP8 model code (config + architecture).

This package mirrors the non-weight files from the HF repo so the ComfyUI node
pack can load the model without downloading the architecture code separately.
Only `model.safetensors` (the 4.25 GB checkpoint) is fetched by the user.
"""

from .configuration_deepseek_v2 import DeepseekV2Config  # noqa: F401
from .modeling_unlimitedsvg import (  # noqa: F401
    UnlimitedSVGConfig,
    UnlimitedSVGModel,
    UnlimitedSVGForCausalLM,
)

__all__ = [
    "DeepseekV2Config",
    "UnlimitedSVGConfig",
    "UnlimitedSVGModel",
    "UnlimitedSVGForCausalLM",
]
