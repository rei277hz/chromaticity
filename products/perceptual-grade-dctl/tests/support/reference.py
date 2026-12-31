"""Translate Resolve's float32 inputs to the public PG 0.1.3 fitter contract."""
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    linear, pg013_fixtures, pg013_reference as ref, pg013_spec,
)
from color_tools.perceptual_grade_lut_fit.pg013_reference import (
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
    return ui(**pg013_fixtures.mixed())


OUTPUT = ui(**pg013_fixtures.OUTPUT)


def _controls(settings):
    result = {}
    for key, value in settings.items():
        if key in ("ui_mode", "ui_clip_negative", "ui_tone_curve_overlay"):
            continue
        name = key.removeprefix("ui_")
        value = float(np.float32(value))
        # An exact host endpoint can round just outside its float64 interval.
        low, high = pg013_spec.LIMITS[name]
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
        raise ValueError("Invalid PG 0.1.3 mode")
    xyz = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    return ref.evaluate_xyz(xyz, _controls(settings), inverse=mode == 1, gamut=GAMUTS.get(mode),
                            clip_negative=mode in GAMUTS and bool(settings.get("ui_clip_negative")))


def enter(xyz):
    """Direct XYZ to signed JMh for the isolated compression check."""
    cones = np.asarray(xyz, dtype=np.float64) @ np.asarray(pg013_spec.XYZ_D65_TO_CONES).T
    t = (pg013_spec.FL * np.abs(cones))**.42 / 27.13
    r, g, b = (np.sign(cones) * np.where(t <= 1., t / (1. + t), (1. + t) / 4.)).T
    a = (2.*r + g + .05*b) / 3.05
    j = 100. * np.sign(a) * (np.abs(a) / pg013_spec.WHITE_RESPONSE)**pg013_spec.GAMMA
    m = pg013_spec.OPPONENT_GAIN
    return np.column_stack((j, m*(r - g + (b - g)/11.), m*(r + g - 2.*b)/9.))


def _xyz(points):
    j = points[:, :1]
    neutral = pg013_spec.WHITE_RESPONSE * np.sign(j) * (np.abs(j)/100.)**(1./pg013_spec.GAMMA)
    response = neutral + points[:, 1:] @ np.asarray(pg013_spec.AB_TO_RESPONSE).T
    r = np.abs(response)
    t = np.where(r <= .5, r/np.maximum(1. - r, .5), 4.*r - 1.)
    cones = np.sign(response) * (27.13*t)**(1./.42) / pg013_spec.FL
    return cones @ np.asarray(pg013_spec.CONES_TO_XYZ_D65).T


def polar(j, radius, degrees):
    j, radius, angle = np.broadcast_arrays(j, radius, np.deg2rad(degrees))
    points = np.stack((j, radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    return _xyz(points.reshape(-1, 3))


