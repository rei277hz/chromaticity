"""Independent reference Linear, official OCIO display processor and Colour metric."""
from functools import lru_cache

import numpy as np
import PyOpenColorIO as ocio

from .linear import AP1_TO_XYZ_D65, XYZ_D65_TO_AP1, reference_matrix
from .metric import reference_ucs

CONFIG = "ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5"
DISPLAY = "Rec.1886 Rec.709 - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"


@lru_cache(maxsize=1)
def display_processor():
    config = ocio.Config.CreateFromFile(CONFIG)
    return config.getProcessor("ACEScg", DISPLAY, VIEW, ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()


def display_encoded(graded_ap1):
    rgb = np.array(graded_ap1, dtype=np.float32, order="C", copy=True)
    display_processor().applyRGB(rgb.reshape(-1, 3))
    return rgb.astype(np.float64)


def replay(theta, input_ap1):
    to_ap1 = XYZ_D65_TO_AP1 @ reference_matrix(theta) @ AP1_TO_XYZ_D65
    codes = display_encoded(input_ap1 @ to_ap1.T)
    # OCIO's XYZ/display matrix round-trip can leave float noise at a
    # nominally zero Rec.709 channel. Apply the physical SDR display range.
    codes = np.clip(codes, 0.0, 1.0)
    return codes, reference_ucs(codes**2.4)
