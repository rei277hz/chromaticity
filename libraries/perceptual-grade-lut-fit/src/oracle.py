"""Independent reference Linear, official OCIO display processor and Colour metric."""
from functools import lru_cache

import numpy as np
import PyOpenColorIO as ocio

from . import (
    full, full_density_after, full_density_after_exponential, full_density_after_gradual,
    full_density_after_gradual_exponential, joint, linear,
)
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


def replay(theta, input_ap1, *, variant="full"):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape not in ((len(linear.NAMES),), (len(joint.NAMES),), (len(full.NAMES),)):
        raise ValueError(f"Expected {len(linear.NAMES)}, {len(joint.NAMES)} or {len(full.NAMES)} Grade controls")
    to_ap1 = linear.XYZ_D65_TO_AP1 @ linear.reference_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    graded = input_ap1 @ to_ap1.T
    if theta.size == len(joint.NAMES):
        graded = joint.reference_guarded_ap1(graded, theta[9:])
    elif theta.size == len(full.NAMES):
        model = {
            "full": full,
            "full-density-after-rational": full_density_after,
            "full-density-after-exponential": full_density_after_exponential,
            "full-density-after-gradual-rational": full_density_after_gradual,
            "full-density-after-gradual-exponential": full_density_after_gradual_exponential,
        }.get(variant)
        if model is None:
            raise ValueError(f"Unknown full-fit variant {variant}")
        graded = model.reference_guarded_ap1(graded, theta)
    codes = display_encoded(graded)
    # OCIO's XYZ/display matrix round-trip can leave float noise at a
    # nominally zero Rec.709 channel. Apply the physical SDR display range.
    codes = np.clip(codes, 0.0, 1.0)
    return codes, reference_ucs(codes**2.4)
