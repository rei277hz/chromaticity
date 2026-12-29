"""FP64 T17 Grade, B17 Output and a direct RGB boundary reference for Resolve."""
from functools import partial

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, appearance, b16_capacity, b17_model, chart, f9_model, linear
from pg_dctl_tools.b15_spec import ORIGINAL as spec


MODELS = tuple(tuple(b17_model.design(layout, path) for path in ("original", "shared"))
               for layout in "ABCD")
DESIGN = MODELS[0][0]
GAMUTS = {2: "ap1", 3: "rec2020", 4: "rec709"}
WHITE = linear.WHITE_XYZ
REC709 = linear.REC709_TO_XYZ_D65
XYZ_RELATIVE_LIMIT = .001
XYZ_ABSOLUTE_FLOOR = 1.e-7
ROUNDTRIP_TOLERANCE = 2.e-8
_CONES_TO_XYZ = np.linalg.solve(appearance.CAT16, np.diag(appearance.CAT16 @ WHITE))


def tolerance(expected):
    return np.maximum(XYZ_RELATIVE_LIMIT * np.max(abs(expected), axis=-1), XYZ_ABSOLUTE_FLOOR)


def ui(**settings):
    return {"ui_" + name: value for name, value in settings.items()}


def mixed():
    """A separate edit for every open slider, usable in both directions."""
    values = dict(exposure=.25, source_x=.318, source_y=.335, cr_balance=.08, yb_balance=-.11,
                  cr_spread=4., yb_spread=-8., cr_heading=4., yb_heading=-6.,
                  input_low_midtones_ev=.5, input_midtones_ev=-.25, input_highlights_ev=.25,
                  midtone_contrast=.7, shadow_contrast=.1, merged_black_level=.5,
                  toning_shadows_a=.25, toning_shadows_b=-.4,
                  toning_low_midtones_a=1., toning_low_midtones_b=.7,
                  toning_midtones_a=-1.3, toning_midtones_b=1.5,
                  toning_white_a=1.7, toning_white_b=-1.,
                  toning_highlights_a=.55, toning_highlights_b=-.3,
                  saturation_contrast=1.15, saturation_stops=-.15,
                  shadow_saturation=.3, highlight_saturation=-.2, warp_neutral_protection=.33)
    for i, hue in enumerate(spec.HUES):
        pair = hue + "_" + spec.HUES[(i + 1) % len(spec.HUES)]
        k = (i - 2.5) / 2.5
        values["warp_exposure_stops_" + hue] = .3 * k
        values["warp_radial_density_" + hue] = -24. * k
        values["warp_radial_hue_offset_" + hue] = 9. * k
        values["warp_midpoint_density_" + pair] = .2 * k
        values["warp_midpoint_hue_" + pair] = -18. * k
    return ui(**values)


OUTPUT = ui(enable_compression=True, compression_knee=.45, compression_edge=.4, compression_shape=.35,
            compression_density=.25, clip_negative=False)


def _name(key):
    if key.endswith("_nits"):
        return key.removesuffix("_nits") + "_ev"
    if key.endswith("_color"):
        return key.removesuffix("_color") + "_saturation"
    return key


# The search reports rotation and separation, but the evaluator consumes
# the two physical headings in the original Linear parameter order.
_NAMES = (*linear.NAMES, *DESIGN.names()[len(linear.NAMES):])
# C uses all 64 floating controls, including Shape.
_INDEX = {_name(name): i for i, name in enumerate(_NAMES) if MODELS[2][0].mask("aces")[i]}


def _controls(settings, layout=spec):
    """Resolve transports numeric UI values in float32, including slider ends."""
    result = dict(layout.DEFAULTS)
    for key, value in settings.items():
        name = key.removeprefix("ui_")
        if name in ("mode", "density_path", "compression_model"):
            continue
        if name in ("enable_compression", "clip_negative"):
            result[name] = bool(value)
            continue
        value = float(np.float32(value))
        low, high = layout.LIMITS[name]
        if value < low and value == np.float32(low):
            value = low
        if value > high and value == np.float32(high):
            value = high
        result[name] = value
    return result


def _pack(controls, design=DESIGN):
    theta = design.reset.copy()
    for name, i in _INDEX.items():
        value = controls[name]
        if 9 <= i < 12:
            value = design.reset[i] * np.exp2(value)
        elif name.startswith("warp_exposure_stops_"):
            value /= design.choice[1]
        elif name == "merged_black_level":
            value /= f9_model.lift_scale(design)
        theta[i] = value
    return theta


def parameters(settings, *, design=DESIGN, layout=spec):
    """Pack the 64 continuous controls for the fitter."""
    return _pack(_controls(settings, layout), design)


def slider_values(theta, *, enable_compression=False, clip_negative=False):
    values = f9_model.physical(theta, DESIGN)
    values[9:12] = np.log2(values[9:12] / DESIGN.reset[9:12])
    return ui(**{key: float(values[i]) for key, i in _INDEX.items()}, enable_compression=enable_compression,
              clip_negative=clip_negative)


def _expand(response):
    """Expand signed opened cone responses directly, including their linear tail."""
    magnitude = np.abs(response)
    low = np.minimum(magnitude, 200.)
    power = 27.13 * low / (400. - low) + .2713 * (magnitude - low)
    return np.sign(response) * power**(1. / .42) / chart.FL


def _xyz(points):
    response = appearance.response_from_ja_ab(points[:, 0], points[:, 1:], chart.AW)
    return _expand(response) @ _CONES_TO_XYZ.T


def polar(j, radius, degrees):
    j, radius, angle = np.broadcast_arrays(j, radius, np.deg2rad(degrees))
    points = np.stack((j, radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    return _xyz(points.reshape(-1, 3))


def _boundary(points, chroma, matrix):
    """Find the first RGB zero in actual chroma at the same hue and |J_A|."""
    neutral = (chart.AW / 3.05) * (np.abs(points[:, 0]) / 100.)**(1. / chart.GAMMA)
    direction = appearance.response_from_ja_ab(np.zeros_like(neutral), points[:, 1:] / chroma[:, None], chart.AW)
    high = -neutral / direction.min(axis=1)
    low = np.zeros_like(high)
    for _ in range(52):
        mid = .5 * (low + high)
        cones = _expand(neutral[:, None] + mid[:, None] * direction)
        rgb = (cones @ _CONES_TO_XYZ.T) @ matrix.T
        inside = np.all(rgb >= 0., axis=1)
        low, high = np.where(inside, mid, low), np.where(inside, high, mid)
    return low


def _shoulder(x, edge, shape, model):
    # Direct log-domain evaluation, independent of both reciprocal implementations.
    p = -1. / np.log2(edge)
    if model == 3:
        x = x + (.75 * shape - .15 * shape**2) * np.maximum(0., x - 1.)**3 / x**2
    t = np.log(x)
    if model == 2:
        q = .5 + .25 * shape
        base = np.logaddexp(np.logaddexp(0., 2. * p * t), np.log(2.) + 2. * p * q * t)
        return np.exp(t - base / (2. * p))
    return np.exp(t - np.logaddexp(0., p * t) / p)


def _output(ap1, theta, gamut, enabled, clip, path, model):
    matrix = ap1_guard.gamut_matrix(gamut)
    xyz = ap1 @ linear.AP1_TO_XYZ_D65.T
    edge, knee, shape, _, density = theta[b17_model.OUTPUT]
    if enabled:
        if model == 1:
            headroom = np.interp(edge, [.125, .25, .99], [.875, .2625, 1.e-7])
            lo, hi = max(1.e-5, headroom / .875), min(1., headroom / .01)
            fraction = np.interp(knee, [0., .65, .99999], [0., 13. / 14., 1.])
            span = (1. - fraction) * hi + fraction * lo
            knee, edge = 1. - span, 1. - headroom / span
        points = chart.reference_enter(ap1)
        chroma = np.linalg.norm(points[:, 1:], axis=1)
        hue = np.rad2deg(np.arctan2(points[:, 2], points[:, 1]))
        scale = b16_capacity.capacity(hue, points[:, 0], gamut)
        active = chroma > knee * scale
        if active.any():
            q = points[active]
            excess = chroma[active] - knee * scale[active]
            width = (1. - knee) * scale[active]
            ratio = np.divide(excess, width, out=np.ones_like(width), where=width > 0.)
            radius = knee * scale[active] + width * _shoulder(ratio, edge, shape, model)
            if density:
                signed = q[:, 0]
                j = np.abs(signed)
                current = scale[active]
                if path == 0:
                    anchor = DESIGN.locations[5]
                    j = np.where(j > 0., j, anchor)
                    axis = np.where(j < anchor, 2. * anchor - anchor**2 / j, j)
                    axis += .9 * density / max(.45, knee) * (radius - chroma[active])
                    moved = np.where(axis < anchor, anchor**2 / (anchor + np.maximum(anchor - axis, 0.)), axis)
                else:
                    u = chroma[active] / np.where(current > 0., current, 1.)
                    v = radius / np.where(current > 0., current, 1.)
                    moved = j * np.exp2(4. * density * (v / (1. + v) - u / (1. + u)))
                q[:, 0] = np.sign(signed) * moved
                updated = b16_capacity.capacity(hue[active], q[:, 0], gamut)
                radius *= np.divide(updated, current, out=np.ones_like(current), where=current > 0.)
            q[:, 1:] *= (radius / chroma[active])[:, None]
            xyz[active] = _xyz(q)
    if clip:
        rgb = xyz @ matrix.T
        xyz = np.maximum(rgb, 0.) @ np.linalg.inv(matrix).T
    return xyz


@partial(jax.jit, static_argnames=("inverse", "display", "model", "path"))
def _grade(theta, scene, *, inverse=False, display=False, model=0, path=0):
    return b17_model.grade(theta, scene, design=MODELS[model][path], inverse=inverse, display=display)


def fit_ap1(pixels, settings):
    """Replay the fitter's interpolated AP1 capacity table on the same inputs."""
    xyz = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    rgb = _grade(parameters(settings), xyz @ linear.XYZ_D65_TO_AP1.T,
                 display=bool(settings.get("ui_enable_compression", False)),
                 model=settings.get("ui_compression_model", 0), path=settings.get("ui_density_path", 0))
    return np.asarray(rgb) @ linear.AP1_TO_XYZ_D65.T


def _open(scene, theta, inverse):
    if not jax.config.x64_enabled:
        raise RuntimeError("T17 reference requires JAX_ENABLE_X64=1")
    # Reuse both compiled directions across small parity probes.
    padded = np.pad(scene, ((0, max(0, 256 - len(scene))), (0, 0)))
    result = np.asarray(_grade(theta, padded, inverse=inverse))[:len(scene)]
    if result.dtype != np.float64 or not np.isfinite(result).all():
        raise ValueError("Expected finite float64 T17 output")
    return result


def open_round_trip_errors(pixels, settings):
    theta = parameters(settings)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    recovered = _open(_open(scene, theta, False), theta, True)
    return np.max(np.abs(recovered - scene) / (1. + np.abs(scene)), axis=1)


def apply(pixels, settings):
    """Evaluate Resolve's float32 XYZ D65 inputs with the float64 Grade."""
    mode = settings.get("ui_mode", settings.get("mode", 0))
    if mode not in (0, 1, *GAMUTS):
        raise ValueError("Invalid T17 mode")
    controls = _controls(settings)
    theta = _pack(controls)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    opened = _open(scene, theta, mode == 1)
    if mode in GAMUTS:
        return _output(opened, theta, GAMUTS[mode], controls["enable_compression"], controls["clip_negative"],
                       settings.get("ui_density_path", 0), settings.get("ui_compression_model", 0))
    return opened @ linear.AP1_TO_XYZ_D65.T
