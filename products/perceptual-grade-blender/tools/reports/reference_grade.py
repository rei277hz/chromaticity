"""Independent lut-fit PG 0.1.3 reference for native Blender display measurements."""

import os

import numpy as np


def reference_rgb(settings, rgb):
    # Only benchmark launchers load the independent evaluator. The installed
    # extension never needs the fitter or its JAX runtime to grade an image.
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    from color_tools.perceptual_grade_lut_fit.pg013_reference import evaluate_rgb

    gamut = {"Linear Rec.709": "rec709", "Linear Rec.2020": "rec2020", "ACEScg": "ap1"}[settings.space]
    return evaluate_rgb(rgb, settings.pg013_controls(), space=settings.space, gamut=gamut)


def reference_palette(settings, inputs):
    if settings.space != "Linear Rec.709":
        raise ValueError("The fixed sRGB display fixture requires Linear Rec.709")
    rgb = reference_rgb(settings, inputs)
    if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1:
        raise ValueError("Reference swatches exceed the display gamut")
    display = np.where(rgb <= .0031308, 12.92 * rgb,
                       1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - .055)
    return np.rint(display * 255).astype(int).tolist(), rgb.tolist()
