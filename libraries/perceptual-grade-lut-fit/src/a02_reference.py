"""Public float64 A02_1000 evaluation in physical slider units.

The forward and inverse equations are those used by the fitter. This module
adapts channels, controls and execution modes, without invoking a solver, score
transform, training data loader or display rendering transform.
"""
from collections.abc import Mapping
from dataclasses import field, make_dataclass
from functools import partial
import json
from numbers import Real
import os
import sys

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax
import numpy as np

from color_tools.color_core import chroma_slope
from . import a02_spec as spec, alt_order_knots, alt_output, ap1_guard, chart, f9_model, linear
from .a02_final import A02_FINAL as DESIGN
from .a02_highlights import CODE, ROUNDTRIP_TOLERANCE


XYZ_RELATIVE_LIMIT = .001
XYZ_ABSOLUTE_FLOOR = 1.e-7
_INDEX = {name: i for i, (name, active) in enumerate(zip(DESIGN.names(), DESIGN.mask("aces"), strict=True))
          if active}
_STAGES = dict(zip(spec.ORDER[1:], DESIGN.order, strict=True))
_RGB = {space: gamut for gamut, space in ap1_guard.GAMUTS.items()}
XYZ = "XYZ D65"


def _validate(self):
    for name, (low, high) in spec.LIMITS.items():
        value = getattr(self, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
            raise ValueError(f"{name} must be finite in [{low}, {high}]")
    if self.input_shadows_ev >= self.input_midtones_ev + 8.:
        raise ValueError("Tone source Shadows must be below Midtones")
    chroma_slope.validate_path(self)
    angles = np.array([getattr(self, "warp_radial_hue_offset_" + hue) for hue in spec.HUES])
    gaps = np.mod(60. + np.roll(angles, -1) - angles, 360.)
    if gaps.min() < spec.MIN_HUE_GAP or abs(gaps.sum() - 360.) > 1.e-8:
        raise ValueError("Warp hue anchors must be separated and wind once")


# Use the same native control declarations for typed fields, defaults and limits.
Settings = make_dataclass("Settings", [
    (name, float, field(default=value)) for name, value in spec.DEFAULTS.items()
], frozen=True, kw_only=True, namespace={"__post_init__": _validate, "__module__": __name__})


def _settings(values):
    if isinstance(values, Settings):
        return values
    if values is None:
        return Settings()
    if not isinstance(values, Mapping):
        raise ValueError("Expected a settings object")
    extra = set(values) - spec.DEFAULTS.keys()
    if extra:
        raise ValueError(f"Unknown A02 controls {sorted(extra)}")
    return Settings(**values)


def _require_x64():
    if not jax.config.x64_enabled:
        raise RuntimeError("A02 evaluation requires JAX_ENABLE_X64=1")


def parameters(controls=None):
    """Pack native settings into a fresh fitter vector, undoing its storage scales."""
    controls = _settings(controls)
    theta = DESIGN.reset.copy()
    for name, index in _INDEX.items():
        if name.endswith("_nits"):
            value = DESIGN.reset[index] * np.exp2(getattr(controls, name[:-5] + "_ev"))
        else:
            value = getattr(controls, name)
            if name.startswith("warp_exposure_stops_"):
                value /= DESIGN.choice[1]
            elif name == "merged_black_level":
                value /= f9_model.lift_scale(DESIGN)
        theta[index] = value
    return theta


def slider_values(theta):
    """Return the physical controls of a fitted vector, including source EV."""
    _require_x64()
    values = f9_model.physical(theta, DESIGN)
    result = {}
    for name, index in _INDEX.items():
        value = values[index]
        if name.endswith("_nits"):
            value = np.log2(value / DESIGN.reset[index])
            name = name[:-5] + "_ev"
        result[name] = float(value)
    return result


def _triples(values):
    data = np.asarray(values, dtype=np.float64)
    if data.shape[-1:] != (3,) or not np.all(np.isfinite(data)):
        raise ValueError("Expected finite (..., 3) color values")
    return data


def _checked(result, inverse):
    data = np.asarray(result)
    if data.dtype != np.float64:
        raise TypeError("A02 evaluation requires float64")
    if not np.isfinite(data).all():
        if inverse:
            raise ValueError("Outside the open inverse domain, check the Compression shoulder")
        raise ValueError("Nonfinite A02 result")
    return data


def _mode(inverse, gamut):
    _require_x64()
    if not isinstance(inverse, bool):
        raise ValueError("inverse must be boolean")
    if gamut is not None and gamut not in ap1_guard.GAMUTS:
        raise ValueError(f"Unknown Output gamut {gamut!r}")
    if inverse and gamut is not None:
        raise ValueError("Output has no unique inverse")


def _linear(theta):
    matrix = np.asarray(linear.linear_matrix(theta[:9]))
    if np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Singular Linear matrix has no inverse")
    return matrix


@partial(jax.jit, static_argnames=("inverse", "display"))
def _grade(theta, scene, *, inverse, display):
    return f9_model.grade(theta, scene, design=DESIGN, inverse=inverse, display=display)


def _output(values, theta, gamut, space=XYZ):
    if ap1_guard.GAMUTS[gamut] == space:
        return np.asarray(alt_output.compress(DESIGN.output, theta, values))
    matrix = ap1_guard.gamut_matrix(gamut)
    if space != XYZ:
        matrix = matrix @ np.linalg.inv(ap1_guard.gamut_matrix(_RGB[space]))
    rgb = alt_output.compress(DESIGN.output, theta, values @ matrix.T)
    return np.asarray(rgb) @ np.linalg.inv(matrix).T


def evaluate_ap1(scene, controls=None, *, inverse=False, gamut=None):
    """Grade signed scene-linear AP1. Output is optional, forward-only, and never an ODT."""
    _mode(inverse, gamut)
    theta = parameters(controls)
    if inverse:
        _linear(theta)
    pixels = _triples(scene)
    flat = pixels.reshape(-1, 3)
    # Small parity probes share one compiled shape per direction.
    padded = np.pad(flat, ((0, max(0, 256 - len(flat))), (0, 0)))
    result = _grade(theta, padded, inverse=inverse, display=gamut == "ap1")
    rgb = np.asarray(result)[:len(flat)]
    if gamut is not None and gamut != "ap1":
        rgb = _output(rgb @ linear.AP1_TO_XYZ_D65.T, theta, gamut) @ linear.XYZ_D65_TO_AP1.T
    return _checked(rgb, inverse).reshape(pixels.shape)


def evaluate_xyz(xyz, controls=None, *, inverse=False, gamut=None):
    """Grade signed XYZ D65, with diffuse white at Y = 1."""
    scene = _triples(xyz) @ linear.XYZ_D65_TO_AP1.T
    return evaluate_ap1(scene, controls, inverse=inverse, gamut=gamut) @ linear.AP1_TO_XYZ_D65.T


def evaluate_rgb(rgb, controls=None, *, space="Linear Rec.709", inverse=False, gamut=None):
    """Use the named linear RGB encoding for both input and output."""
    if space not in _RGB:
        raise ValueError(f"Unknown RGB space {space!r}")
    if space == "ACEScg":
        return evaluate_ap1(rgb, controls, inverse=inverse, gamut=gamut)
    matrix = ap1_guard.gamut_matrix(_RGB[space])
    xyz = _triples(rgb) @ np.linalg.inv(matrix).T
    return evaluate_xyz(xyz, controls, inverse=inverse, gamut=gamut) @ matrix.T


def evaluate_stage(stage, values, controls=None, *, inverse=False, gamut=None):
    """Linear and Output take XYZ D65. All interior stages take open (J_A, a, b)."""
    _mode(inverse, gamut)
    pixels = _triples(values)
    theta = parameters(controls)
    if stage == "output":
        if gamut is None:
            raise ValueError("Output requires a destination gamut")
        result = _output(pixels, theta, gamut)
    elif gamut is not None:
        raise ValueError("Only Output accepts a gamut")
    elif stage == "linear":
        matrix = np.linalg.inv(_linear(theta)) if inverse else np.asarray(linear.linear_matrix(theta[:9]))
        result = pixels @ matrix.T
    elif stage in _STAGES:
        knots = alt_order_knots.knots(DESIGN.locations)
        effective = f9_model.settings(theta, knots, DESIGN)
        result = f9_model.advance(_STAGES[stage], effective, pixels, knots, DESIGN, inverse=inverse)
    else:
        raise ValueError(f"Unknown stage {stage!r}")
    return _checked(result, inverse)


def evaluate_stack(values, grades, directions=None, *, inverse=False, space=XYZ, gamut=None):
    """Compose open grades, optionally applying the last entry’s Output once.

    Directions are 'forward' or 'inverse'. Inverting a stack reverses order
    and flips every direction.
    """
    _mode(inverse, gamut)
    if not isinstance(grades, (list, tuple)) or not grades:
        raise ValueError("Expected a nonempty list of grades")
    if directions is None:
        directions = ["forward"] * len(grades)
    if len(grades) != len(directions) or any(d not in ("forward", "inverse") for d in directions):
        raise ValueError("Expected one forward or inverse direction per grade")
    steps = list(zip(grades, directions, strict=True))
    if inverse:
        steps.reverse()
    evaluate = evaluate_xyz if space == XYZ else partial(evaluate_rgb, space=space)
    for controls, direction in steps:
        values = evaluate(values, controls, inverse=(direction == "inverse") != inverse)
    if gamut is not None:
        # Output belongs to the consuming Stack even if its last entry runs in reverse.
        return _checked(_output(values, parameters(grades[-1]), gamut, space), False)
    return values


def request(values, *, controls=None, grades=None, directions=None, stage=None,
            inverse=False, space=XYZ, gamut=None):
    """Evaluate a JSON request for a single grade, stack or native stage."""
    if stage is not None:
        if grades is not None or directions is not None or space != XYZ:
            raise ValueError("A stage takes only native values and controls")
        result = evaluate_stage(stage, values, controls, inverse=inverse, gamut=gamut)
    else:
        if grades is not None and controls is not None:
            raise ValueError("Use controls or grades")
        result = evaluate_stack(values, [controls] if grades is None else grades, directions,
                                inverse=inverse, space=space, gamut=gamut)
    return {"model": CODE, "values": result.tolist()}


def main():
    try:
        print(json.dumps(request(**json.load(sys.stdin)), allow_nan=False))
    except (ValueError, TypeError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
