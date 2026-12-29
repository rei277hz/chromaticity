"""Compare the fixed shoulder DCTL with its corresponding T17 FP64 evaluator."""
from dataclasses import replace
from functools import partial

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b22_capacity, b22_model, chart, linear
from pg_dctl_tools import b15_spec
from . import b15_reference as t17, fixed_reference


class Reference:
    GAMUTS, REC709, WHITE = t17.GAMUTS, t17.REC709, t17.WHITE
    ROUNDTRIP_TOLERANCE = t17.ROUNDTRIP_TOLERANCE
    XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT = t17.XYZ_ABSOLUTE_FLOOR, t17.XYZ_RELATIVE_LIMIT
    mixed, tolerance, ui = staticmethod(t17.mixed), staticmethod(t17.tolerance), staticmethod(t17.ui)
    OUTPUT = t17.ui(compression_strength=.72, compression_knee=.55, compression_density=.35, clip_negative=0)

    def __init__(self, *, rounded=False, b26_layout=None):
        self.white_index = None
        if b26_layout is not None:
            from color_tools.perceptual_grade_lut_fit import a02_spec, b26_frozen, b26_model, b26_white_model as b26_white

            # Reconstruct the two study rows independently of the generated DCTL constants.
            base = b26_frozen.design()
            knots = list(base.locations)
            if b26_layout == 0:
                knots[3] = a02_spec.neutral(203. * 2.**-4.5)
                self.DESIGN = replace(base, locations=tuple(knots))
                self.grade = b26_model.grade
            elif b26_layout == 28:
                knots[7] = knots[8] = a02_spec.neutral(1000.)
                self.DESIGN = b26_white.Design.read(dict(base.fields(), locations=knots, white_contrast=True))
                self.grade = b26_white.grade
                self.white_index = b26_white.CONTRAST
            else:
                raise ValueError("Unknown B26 preview layout")
            self.layout = b15_spec.b26(b26_layout)
        elif rounded:
            from color_tools.perceptual_grade_lut_fit import b25_model

            self.DESIGN = b25_model.frozen()
            self.grade = b25_model.grade
            self.layout = b15_spec.rounded()
        else:
            self.DESIGN = b22_model.design()
            self.grade = b22_model.grade
            self.layout = b15_spec.ORIGINAL
        self.CODE = self.DESIGN.key

    def parameters(self, settings):
        theta = fixed_reference.parameters(settings, design=self.DESIGN, output=b22_model.OUTPUT, layout=self.layout)
        # White Contrast uses a reserved slot absent from the original T17 control map.
        if self.white_index is not None:
            theta[self.white_index] = np.float32(settings.get("ui_white_contrast", 0.))
        return theta

    @partial(jax.jit, static_argnames=("self", "mode"))
    def _grade(self, theta, scene, mode):
        # The fit model applies AP1 Output inside the chart. For other output
        # spaces, evaluate the same shoulder on the open result in that gamut.
        rgb = self.grade(theta, scene, design=self.DESIGN, inverse=mode == 1, display=mode == 2)
        if mode in (3, 4):
            points = b22_capacity.compress(
                chart.enter(rgb), theta[b22_model.KNEE], theta[b22_model.DENSITY],
                theta[b22_model.STRENGTH], self.GAMUTS[mode],
            )
            rgb = ap1_guard.decode(chart.close(points))
        return rgb

    def open_round_trip_errors(self, pixels, settings):
        theta = self.parameters(settings)
        scene = np.asarray(pixels, dtype=np.float32).reshape(-1, 3) @ linear.XYZ_D65_TO_AP1.T
        recovered = np.asarray(self._grade(theta, self._grade(theta, scene, 0), 1))
        return np.max(np.abs(recovered - scene) / (1. + np.abs(scene)), axis=1)

    def apply(self, pixels, settings):
        return fixed_reference.apply(pixels, settings, grade=self._grade, parameters=self.parameters)
