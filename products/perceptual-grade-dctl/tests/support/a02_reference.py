"""Translate Resolve's float32 inputs to the public A02_1000 fitter contract."""
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_fixtures, a02_reference as ref, a02_spec, ap1_guard, linear,
)
from color_tools.perceptual_grade_lut_fit.a02_reference import (
    CODE, DESIGN, ROUNDTRIP_TOLERANCE, XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT,
)


GAMUTS = {2: "ap1", 3: "rec2020", 4: "rec709"}
WHITE = linear.WHITE_XYZ
REC709 = linear.REC709_TO_XYZ_D65
polar = a02_fixtures.polar


def tolerance(expected):
    """Per-pixel peak-relative tolerance for float32 output in linear XYZ."""
    return np.maximum(XYZ_RELATIVE_LIMIT * np.max(abs(expected), axis=-1), XYZ_ABSOLUTE_FLOOR)


def ui(**settings):
    return {"ui_" + name: value for name, value in settings.items()}


def mixed():
    return ui(**a02_fixtures.mixed())


OUTPUT = ui(**a02_fixtures.OUTPUT)


def _controls(settings):
    result = {}
    for key, value in settings.items():
        if key in ("ui_mode", "ui_plot_mode", "ui_plot_placement"):
            continue
        name = key.removeprefix("ui_")
        value = float(np.float32(value))
        # An exact host endpoint can round just outside its float64 interval.
        low, high = a02_spec.LIMITS[name]
        if value < low and value == np.float32(low):
            value = low
        if value > high and value == np.float32(high):
            value = high
        result[name] = value
    return result


def slider_values(theta):
    return ui(**ref.slider_values(theta))


def parameters(settings):
    return ref.parameters(_controls(settings))


def open_round_trip_errors(pixels, settings):
    """Measure normalized AP1 error without rounding the intermediate result."""
    controls = _controls(settings)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    forward = ref.evaluate_ap1(scene, controls)
    recovered = ref.evaluate_ap1(forward, controls, inverse=True)
    return np.max(abs(recovered - scene) / (1. + abs(scene)), axis=1)


def apply(pixels, settings):
    """Use Resolve's input precision, then evaluate all equations in float64."""
    mode = settings.get("ui_mode", 0)
    if mode not in (0, 1, *GAMUTS):
        raise ValueError("Invalid A02 mode")
    xyz = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    return ref.evaluate_xyz(xyz, _controls(settings), inverse=mode == 1, gamut=GAMUTS.get(mode))
