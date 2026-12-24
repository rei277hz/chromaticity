"""Evaluate Resolve control values with the live 1,000-nit A02 fitter in float64."""
from functools import partial

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_output, ap1_guard, chart, f9_model, linear
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000 as DESIGN, CODE, ROUNDTRIP_TOLERANCE


GAMUTS = {2: "ap1", 3: "rec2020", 4: "rec709"}
WHITE = linear.WHITE_XYZ
REC709 = linear.REC709_TO_XYZ_D65
XYZ_RELATIVE_LIMIT = .001
XYZ_ABSOLUTE_FLOOR = 1.e-7
_SOURCE = ("input_shadows_nits", "input_midtones_nits", "input_highlights_nits")
_INDEX = {name: i for i, (name, active) in enumerate(zip(DESIGN.names(), DESIGN.mask("aces"), strict=True))
          if active}


def tolerance(expected):
    """Per-pixel peak-relative tolerance for float32 output in linear XYZ."""
    return np.maximum(XYZ_RELATIVE_LIMIT * np.max(abs(expected), axis=-1), XYZ_ABSOLUTE_FLOOR)


def ui(**settings):
    return {"ui_" + name: value for name, value in settings.items()}


def slider_values(theta):
    """Convert the fitter's internal vector to native Resolve control values."""
    values = f9_model.physical(theta, DESIGN)
    result = {}
    for name, index in _INDEX.items():
        value = values[index]
        if name in _SOURCE:
            value = np.log2(value / DESIGN.reset[index])
            name = name.removesuffix("_nits") + "_ev"
        result["ui_" + name] = float(value)
    return result


def parameters(settings):
    """Undo the fitter's EV and lift scales before calling grade()."""
    theta = DESIGN.reset.copy()
    for control, value in settings.items():
        if control == "ui_mode":
            continue
        name = control.removeprefix("ui_")
        value = float(np.float32(value))
        if name.endswith("_ev"):
            name = name.removesuffix("_ev") + "_nits"
            value = DESIGN.reset[_INDEX[name]] * np.exp2(value)
        elif name.startswith("warp_exposure_stops_"):
            value /= DESIGN.choice[1]
        elif name == "merged_black_level":
            # Measure the conversion with a unit displacement on the same design.
            i = _INDEX[name]
            theta[i] = 1.
            value /= f9_model.physical(theta, DESIGN)[i]
        theta[_INDEX[name]] = value
    return theta


@partial(jax.jit, static_argnames=("inverse", "display"))
def _grade(theta, scene, *, inverse, display):
    return f9_model.grade(theta, scene, design=DESIGN, inverse=inverse, display=display)


def open_round_trip_errors(pixels, settings):
    """Measure the fitter's normalized AP1 error without rounding the intermediate grade to float32."""
    theta = parameters(settings)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    forward = _grade(theta, scene, inverse=False, display=False)
    recovered = _grade(theta, forward, inverse=True, display=False)
    if forward.dtype != np.float64 or recovered.dtype != np.float64:
        raise TypeError("The reference round trip requires float64")
    return np.max(abs(np.asarray(recovered) - scene) / (1. + abs(scene)), axis=1)


def apply(pixels, settings):
    """Start with the host's exact float32 inputs and evaluate in float64."""
    if not jax.config.x64_enabled:
        raise RuntimeError("A02 replay requires JAX_ENABLE_X64=1")
    mode = settings.get("ui_mode", 0)
    if mode not in (0, 1, *GAMUTS):
        raise ValueError("Invalid A02 mode")
    theta = parameters(settings)
    scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
    # All small synthetic probes share one compiled shape per direction.
    padded = np.pad(scene, ((0, max(0, 256 - len(scene))), (0, 0)))
    result = _grade(theta, padded, inverse=mode == 1, display=mode == 2)
    if result.dtype != np.float64:
        raise TypeError("A02 grade did not evaluate in float64")
    xyz = np.asarray(result)[:len(scene)] @ linear.AP1_TO_XYZ_D65.T
    if mode in (3, 4):
        # The fit model offers the shoulder in AP1. Its RGB equation works
        # unchanged in either D65 output gamut after converting the open result.
        matrix = ap1_guard.gamut_matrix(GAMUTS[mode])
        compressed = alt_output.compress(DESIGN.output, theta, xyz @ matrix.T)
        xyz = np.asarray(compressed) @ np.linalg.inv(matrix).T
    return xyz


def polar(j, radius, degrees):
    """Make linear XYZ probes at named positions of the opened modCAM16 chart."""
    j, radius, angle = np.broadcast_arrays(j, radius, np.deg2rad(degrees))
    points = np.stack((j, radius * np.cos(angle), radius * np.sin(angle)), axis=-1).reshape(-1, 3)
    return np.asarray(ap1_guard.decode(chart.close(points))) @ linear.AP1_TO_XYZ_D65.T


def mixed():
    """A reproducible synthetic grade with a separate edit on every open control."""
    controls = ui(exposure=.25, source_x=.318, source_y=.335, cr_balance=.08, yb_balance=-.11,
                  cr_spread=4., yb_spread=-8., cr_heading=4., yb_heading=-6.,
                  input_shadows_ev=.5, input_midtones_ev=-.25, input_highlights_ev=.25,
                  tone_tangent_stops=.7, shadow_contrast=.1, color_follows_contrast=.45,
                  merged_black_level=.5, toning_shadows_a=.25, toning_shadows_b=-.4,
                  toning_low_midtones_a=1., toning_low_midtones_b=.7,
                  toning_midtones_a=-1.3, toning_midtones_b=1.5,
                  toning_white_a=1.7, toning_white_b=-1.,
                  toning_highlights_a=.55, toning_highlights_b=-.3,
                  saturation_contrast=1.15, saturation_stops=-.15,
                  sqrt_chroma_compression_strength=.2, saturation_knee=.53,
                  compression_slope=.35, warp_neutral_protection=.33)
    hues = ("red", "yellow", "green", "cyan", "blue", "magenta")
    for i, hue in enumerate(hues):
        pair = hue + "_" + hues[(i + 1) % len(hues)]
        k = (i - 2.5) / 2.5
        controls["ui_warp_exposure_stops_" + hue] = .3 * k
        controls["ui_warp_radial_density_" + hue] = -24. * k
        controls["ui_warp_radial_hue_offset_" + hue] = 9. * k
        controls["ui_warp_midpoint_density_" + pair] = .2 * k
        controls["ui_warp_midpoint_hue_" + pair] = -18. * k
    return controls


OUTPUT = ui(output_cyan_threshold=.38, output_magenta_threshold=.56,
            output_yellow_threshold=.73, output_shared_limit=1.32)
