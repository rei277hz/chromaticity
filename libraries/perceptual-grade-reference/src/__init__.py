"""Independent mathematical reference implementation."""

from .dctl_stages import (
    AdaptanceStage,
    AdaptanceSettings,
    AppearanceStage,
    AppearanceSettings,
    ToneStage,
    ToneStageSettings,
)
from .export import OutputCompressionSettings, OutputDensitySettings
from .inverse import InverseResult
from .model import LinearSettings, Model, Settings
from .output_direct import (
    DirectFocusDensityOutputSettings, DirectFocusOutputSettings, direct_focus_output,
)
from .stack import Stack
from .stack_bake import BakeStack
from .warp6 import (
    Warp6,
    Warp6InvertibilityWitness,
    Warp6Settings,
    certificate as warp6_certificate,
    conservative_witness as warp6_conservative_witness,
)

__all__ = (
    "AdaptanceSettings",
    "AdaptanceStage",
    "AppearanceStage",
    "AppearanceSettings",
    "BakeStack",
    "DirectFocusOutputSettings",
    "DirectFocusDensityOutputSettings",
    "direct_focus_output",
    "InverseResult",
    "LinearSettings",
    "Model",
    "OutputCompressionSettings",
    "OutputDensitySettings",
    "Settings",
    "Stack",
    "ToneStageSettings",
    "ToneStage",
    "Warp6",
    "Warp6InvertibilityWitness",
    "Warp6Settings",
    "warp6_certificate",
    "warp6_conservative_witness",
)
