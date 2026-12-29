"""Translate Resolve's float32 inputs to the public PG 0.1 fitter contract."""
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    appearance, linear, pg01_fixtures, pg01_reference as ref, pg01_spec,
)
from color_tools.perceptual_grade_lut_fit.pg01_reference import (
    CODE, DESIGN, ROUNDTRIP_TOLERANCE, XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT,
)


GAMUTS = {2: "ap1", 3: "rec2020", 4: "rec709"}
WHITE = linear.WHITE_XYZ
REC709 = linear.REC709_TO_XYZ_D65


def tolerance(expected):
    """Per-pixel peak-relative tolerance for float32 output in linear XYZ."""
    return np.maximum(XYZ_RELATIVE_LIMIT * np.max(abs(expected), axis=-1), XYZ_ABSOLUTE_FLOOR)


def ui(**settings):
    return {"ui_" + name: value for name, value in settings.items()}


def mixed():
    return ui(**pg01_fixtures.mixed())


OUTPUT = ui(**pg01_fixtures.OUTPUT)


def _controls(settings):
    result = {}
    for key, value in settings.items():
        if key in ("ui_mode", "ui_clip_negative", "ui_tone_curve_overlay"):
            continue
        name = key.removeprefix("ui_")
        value = float(np.float32(value))
        # An exact host endpoint can round just outside its float64 interval.
        low, high = pg01_spec.LIMITS[name]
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
        raise ValueError("Invalid PG 0.1 mode")
    xyz = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    return ref.evaluate_xyz(xyz, _controls(settings), inverse=mode == 1, gamut=GAMUTS.get(mode),
                            clip_negative=mode in GAMUTS and bool(settings.get("ui_clip_negative")))


def _expand(response):
    """Expand signed opened cone responses directly, including their linear tail."""
    magnitude = np.abs(response)
    low = np.minimum(magnitude, 200.)
    power = 27.13 * low / (400. - low) + .2713 * (magnitude - low)
    return np.sign(response) * power**(1. / .42) / pg01_spec.FL


def _xyz(points):
    cones_to_xyz = np.linalg.solve(appearance.CAT16, np.diag(appearance.CAT16 @ WHITE))
    response = appearance.response_from_ja_ab(points[:, 0], points[:, 1:], pg01_spec.AW)
    return _expand(response) @ cones_to_xyz.T


def polar(j, radius, degrees):
    j, radius, angle = np.broadcast_arrays(j, radius, np.deg2rad(degrees))
    points = np.stack((j, radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    return _xyz(points.reshape(-1, 3))


