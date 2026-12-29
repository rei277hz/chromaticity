"""Resolve control packing and output clipping shared by both fixed-shoulder builds."""
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, linear
from pg_dctl_tools import b15_spec
from . import b15_reference as t17


def parameters(settings, *, design, output, layout=b15_spec.ORIGINAL):
    theta = design.reset.copy()
    grade = design.mask("xyz")
    opened = {k: v for k, v in settings.items() if not k.startswith("ui_compression_")}
    theta[grade] = t17.parameters(opened, design=design, layout=layout)[grade]
    for i in output:
        name = "ui_" + design.names()[i]
        if name in settings:
            theta[i] = np.float32(settings[name])
    return theta


def apply(pixels, settings, *, grade, parameters):
    mode = settings.get("ui_mode", 0)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    rgb = np.asarray(grade(parameters(settings), scene, mode))
    if rgb.dtype != np.float64 or not np.isfinite(rgb).all():
        raise ValueError("T17 reference requires finite FP64 output")
    xyz = rgb @ linear.AP1_TO_XYZ_D65.T
    if mode in t17.GAMUTS and settings.get("ui_clip_negative"):
        matrix = ap1_guard.gamut_matrix(t17.GAMUTS[mode])
        xyz = np.maximum(xyz @ matrix.T, 0.) @ np.linalg.inv(matrix).T
    return xyz
