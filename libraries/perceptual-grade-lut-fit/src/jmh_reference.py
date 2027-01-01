"""Float64 scene, stage and stack evaluation shared by the signed JMh models."""
from collections.abc import Mapping
from dataclasses import field, make_dataclass
from functools import partial
import json
from numbers import Real
import sys

import jax
import numpy as np

from . import ap1_guard, f9_model, linear, pg012_model as output_model


XYZ = "XYZ D65"
XYZ_RELATIVE_LIMIT = .001
XYZ_ABSOLUTE_FLOOR = 1.e-7
ROUNDTRIP_TOLERANCE = 2.e-8
_RGB = {space: gamut for gamut, space in ap1_guard.GAMUTS.items()}


def indices(design):
    names = list(design.names())
    names[:9] = linear.NAMES
    names[9] = "toe_lift_ev"
    return {names[i].replace("_nits", "_ev").replace("_color", "_saturation"): i
            for i in np.flatnonzero(design.mask("aces"))}


def _validate(spec, self):
    for name, (low, high) in spec.LIMITS.items():
        value = getattr(self, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
            raise ValueError(f"{name} must be finite in [{low}, {high}]")
    low = spec.neutral(spec.TONE_NITS[0] * 2.**-self.toe_lift_ev)
    mid = spec.neutral(spec.TONE_NITS[1] * 2.**self.input_midtones_ev)
    if mid < low + spec.MIN_TONE_GAP - 1.e-12:
        raise ValueError("Toe Lift input must be at least 0.1 J below Midtones")
    angles = np.array([getattr(self, "warp_radial_hue_offset_" + hue) for hue in spec.HUES])
    gaps = np.mod(60. + np.roll(angles, -1) - angles, 360.)
    if gaps.min() < spec.MIN_HUE_GAP or abs(gaps.sum() - 360.) > 1.e-8:
        raise ValueError("Warp hue anchors must be separated and wind once")


def _require_x64():
    if not jax.config.x64_enabled:
        raise RuntimeError("JMh evaluation requires JAX_ENABLE_X64=1")


def _triples(values):
    data = np.asarray(values, dtype=np.float64)
    if data.shape[-1:] != (3,) or not np.all(np.isfinite(data)):
        raise ValueError("Expected finite (..., 3) color values")
    return data


def _checked(result):
    data = np.asarray(result)
    if data.dtype != np.float64 or not np.isfinite(data).all():
        raise ValueError("Expected finite JMh float64 result")
    return data


def _mode(inverse, gamut, clip_negative):
    _require_x64()
    if not isinstance(inverse, bool) or not isinstance(clip_negative, bool):
        raise ValueError("inverse and clip_negative must be boolean")
    if gamut is None:
        if clip_negative:
            raise ValueError("Clip Negative requires Output")
    elif gamut not in ap1_guard.GAMUTS or inverse:
        raise ValueError("Output is forward only and requires a known destination gamut")


@partial(jax.jit, static_argnames=("gamut", "compress"))
def _compress(scene, theta, gamut, compress=output_model.compress):
    points = output_model.enter(scene)
    mapped = compress(points, theta[output_model.KNEE], theta[output_model.DENSITY],
                      theta[output_model.STRENGTH], gamut)
    changed = jax.numpy.any(points != mapped, axis=-1, keepdims=True)
    return jax.numpy.where(changed, output_model.leave(mapped), scene)


def _output(scene, theta, gamut, clip_negative, *, compress=output_model.compress):
    if theta[output_model.STRENGTH]:
        scene = np.asarray(_compress(scene, theta, gamut, compress))
    if clip_negative:
        matrix = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        scene = np.maximum(scene @ matrix.T, 0.) @ np.linalg.inv(matrix).T
    return scene


class Evaluator:
    """Bind one physical contract to its Grade evaluator without changing process-wide defaults."""

    def __init__(self, spec, model, module, *, compress=output_model.compress, output_names=None, pack_output=None):
        self.spec = spec
        self.model = model
        self.design = model.design()
        self._output = partial(_output, compress=compress)
        self._pack_output = pack_output
        self._names = output_names or {}
        self.indices = {self._names.get(k, k): v for k, v in indices(self.design).items()}
        self.stages = dict(zip(spec.ORDER[1:], self.design.order, strict=True))
        self.Settings = make_dataclass("Settings", [
            (name, float, field(default=value)) for name, value in spec.DEFAULTS.items()
        ], frozen=True, kw_only=True, namespace={"__post_init__": lambda values: _validate(spec, values),
                                                "__module__": module})
        self._grade = jax.jit(partial(model.grade, design=self.design), static_argnames=("inverse",))

    def _settings(self, values):
        if isinstance(values, self.Settings):
            return values
        if values is None:
            return self.Settings()
        if not isinstance(values, Mapping) or set(values) - self.spec.DEFAULTS.keys():
            raise ValueError(f"Expected {self.spec.MODEL} controls")
        return self.Settings(**values)

    def parameters(self, controls=None):
        """Pack physical headings, EV offsets and slider values into a fitter vector."""
        controls = self._settings(controls)
        theta = self.design.reset.copy()
        for name, index in self.indices.items():
            value = getattr(controls, name)
            if name.endswith("_ev"):
                value = self.design.reset[index] * np.exp2(-value if name == "toe_lift_ev" else value)
            elif name.startswith("warp_exposure_stops_"):
                value /= self.design.choice[1]
            elif name == "merged_black_level":
                value /= f9_model.lift_scale(self.design)
            theta[index] = value
        return self._pack_output(theta) if self._pack_output else theta

    def slider_values(self, theta):
        """Unpack a fitted vector, including the three numerical Output controls."""
        _require_x64()
        values = self.model.controls(self.design, theta, "aces")
        return values["grade"] | {self._names.get(k, k): v for k, v in values["output"].items()}

    def _linear(self, theta, inverse):
        matrix = np.asarray(linear.linear_matrix(theta[:9], self.design.linear_axes))
        if not inverse:
            return matrix
        if np.linalg.matrix_rank(matrix) < 3:
            raise ValueError("Singular Linear matrix has no inverse")
        return np.linalg.inv(matrix)

    def _ap1(self, values, steps, output_controls, gamut, clip_negative):
        pixels = _triples(values)
        flat = pixels.reshape(-1, 3)
        # Reuse the same compiled shape for all small parity probes.
        scene = np.pad(flat, ((0, max(0, 256 - len(flat))), (0, 0)))
        for theta, inverse in steps:
            if inverse:
                self._linear(theta, True)
            scene = _checked(self._grade(theta, scene, inverse=inverse))
        if gamut is not None:
            scene = self._output(scene, self.parameters(output_controls), gamut, clip_negative)
        return _checked(scene)[:len(flat)].reshape(pixels.shape)

    def evaluate_ap1(self, scene, controls=None, *, inverse=False, gamut=None, clip_negative=False):
        """Grade signed ACEScg. Optional Output is applied once after the open Grade."""
        _mode(inverse, gamut, clip_negative)
        return self._ap1(scene, [(self.parameters(controls), inverse)], controls, gamut, clip_negative)

    def evaluate_xyz(self, xyz, controls=None, **options):
        """Grade signed scene-linear XYZ D65, with 203-nit white at Y = 1."""
        scene = _triples(xyz) @ linear.XYZ_D65_TO_AP1.T
        return _checked(self.evaluate_ap1(scene, controls, **options) @ linear.AP1_TO_XYZ_D65.T)

    def evaluate_rgb(self, rgb, controls=None, *, space="Linear Rec.709", **options):
        if space not in _RGB:
            raise ValueError(f"Unknown RGB space {space!r}")
        if space == "ACEScg":
            return self.evaluate_ap1(rgb, controls, **options)
        matrix = ap1_guard.gamut_matrix(_RGB[space])
        return _checked(self.evaluate_xyz(_triples(rgb) @ np.linalg.inv(matrix).T, controls, **options) @ matrix.T)

    def evaluate_stage(self, stage, values, controls=None, *, inverse=False, gamut=None, clip_negative=False):
        """Linear and Output take XYZ D65. Interior stages take open (J, M cos h, M sin h)."""
        _mode(inverse, gamut, clip_negative)
        pixels = _triples(values)
        theta = self.parameters(controls)
        if stage == "output":
            if gamut is None:
                raise ValueError("Output requires a destination gamut")
            scene = self._output(pixels @ linear.XYZ_D65_TO_AP1.T, theta, gamut, clip_negative)
            result = scene @ linear.AP1_TO_XYZ_D65.T
        elif gamut is not None:
            raise ValueError("Only Output accepts a gamut")
        elif stage == "linear":
            result = pixels @ self._linear(theta, inverse).T
        elif stage in self.stages:
            step = self.model.prepare_stage(jax.numpy.asarray(theta), self.design)
            result = step(self.stages[stage], jax.numpy.asarray(pixels), inverse=inverse)
        else:
            raise ValueError(f"Unknown stage {stage!r}")
        return _checked(result)

    def evaluate_stack(self, values, grades, directions=None, *, inverse=False, space=XYZ, gamut=None,
                       output=None, clip_negative=False):
        """Compose zero or more open Grades, followed by the stack's forward-only Output."""
        _mode(inverse, gamut, clip_negative)
        if not isinstance(grades, (list, tuple)):
            raise ValueError("Expected a list of grades")
        if directions is None:
            directions = ["forward"] * len(grades)
        if len(grades) != len(directions) or any(d not in ("forward", "inverse") for d in directions):
            raise ValueError("Expected one forward or inverse direction per grade")
        if output is not None and (gamut is None or not isinstance(output, Mapping)
                                   or set(output) - set(self.spec.OUTPUT_NAMES)):
            raise ValueError("Stack Output requires a gamut and only Output settings")
        if space not in _RGB and space != XYZ:
            raise ValueError(f"Unknown color space {space!r}")
        steps = [(self.parameters(c), (d == "inverse") != inverse) for c, d in zip(grades, directions, strict=True)]
        if inverse:
            steps.reverse()
        pixels = _triples(values)
        if not steps and gamut is None:
            return pixels.copy()
        if space == "ACEScg":
            return self._ap1(pixels, steps, output, gamut, clip_negative)
        matrix = linear.AP1_TO_XYZ_D65
        if space != XYZ:
            matrix = ap1_guard.gamut_matrix(_RGB[space]) @ matrix
        scene = pixels @ np.linalg.inv(matrix).T
        return _checked(self._ap1(scene, steps, output, gamut, clip_negative) @ matrix.T)

    def request(self, values, *, controls=None, grades=None, directions=None, stage=None,
                inverse=False, space=XYZ, gamut=None, output=None, clip_negative=False):
        options = dict(inverse=inverse, gamut=gamut, clip_negative=clip_negative)
        if stage is not None:
            if grades is not None or directions is not None or space != XYZ or output is not None:
                raise ValueError("A stage takes only native values and controls")
            result = self.evaluate_stage(stage, values, controls, **options)
        elif grades is not None:
            if controls is not None:
                raise ValueError("Use controls or grades")
            result = self.evaluate_stack(values, grades, directions, space=space, output=output, **options)
        else:
            if directions is not None or output is not None:
                raise ValueError("directions and output are Stack arguments")
            evaluate = self.evaluate_xyz if space == XYZ else partial(self.evaluate_rgb, space=space)
            result = evaluate(values, controls, **options)
        return {"model": self.spec.MODEL, "values": result.tolist()}

    def main(self):
        try:
            print(json.dumps(self.request(**json.load(sys.stdin)), allow_nan=False))
        except (ValueError, TypeError) as error:
            print(json.dumps({"error": str(error)}), file=sys.stderr)
            raise SystemExit(2) from error
