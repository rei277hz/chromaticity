"""Independent reference Linear, official OCIO display processor and Colour metric."""
from functools import lru_cache

import numpy as np
import PyOpenColorIO as ocio

from . import joint, linear, objective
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


def scene(theta, input_ap1, *, variant=None, limit_to_gamut=True, gamut="ap1"):
    theta = np.asarray(theta, dtype=np.float64)
    model = objective.controls(theta, variant)
    to_ap1 = linear.XYZ_D65_TO_AP1 @ linear.reference_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    graded = input_ap1 @ to_ap1.T
    if model is joint:
        graded = joint.reference_guarded_ap1(graded, theta[9:])
    elif model is not linear:
        graded = model.reference_guarded_ap1(
            graded, theta, limit_to_gamut=limit_to_gamut, gamut=gamut)
    return graded


def _display_codes(graded):
    # OCIO's XYZ/display matrix round-trip can leave float noise at a
    # nominally zero Rec.709 channel. Apply the physical SDR display range.
    return np.clip(display_encoded(graded), 0.0, 1.0)


def display_linear(graded):
    """Decode the ACES 2.0 view's BT.1886 codes to relative linear Rec.709."""
    return _display_codes(graded)**2.4


def replay(theta, input_ap1, *, variant=None, limit_to_gamut=True, gamut="ap1"):
    codes = _display_codes(scene(theta, input_ap1, variant=variant,
                                 limit_to_gamut=limit_to_gamut, gamut=gamut))
    return codes, reference_ucs(codes**2.4)
