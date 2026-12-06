"""Independent six-stage reference for native Blender display measurements."""

from dataclasses import asdict

import numpy as np

from color_tools.perceptual_grade_reference import model


def reference_rgb(settings, rgb):
    output = settings.output
    reference = model.Settings(
        linear=model.LinearSettings(**asdict(settings.linear)),
        warp=asdict(settings.warp), tone=asdict(settings.tone),
        adaptance=asdict(settings.adaptance), appearance=asdict(settings.appearance),
        output_density=dict(amount=output.density, pivot=output.density_pivot),
        output_compression=dict(enabled=output.saturation_compression,
                                knee=output.saturation_knee, ceiling=output.saturation_ceiling),
    )
    return model.Model(reference, space=settings.space).forward(rgb)


def reference_palette(settings, inputs):
    if settings.space != "Linear Rec.709":
        raise ValueError("The fixed sRGB display fixture requires Linear Rec.709")
    rgb = reference_rgb(settings, inputs)
    if not np.isfinite(rgb).all() or np.min(rgb) < 0 or np.max(rgb) > 1:
        raise ValueError("Reference swatches exceed the display gamut")
    display = np.where(rgb <= .0031308, 12.92 * rgb,
                       1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - .055)
    return np.rint(display * 255).astype(int).tolist(), rgb.tolist()
