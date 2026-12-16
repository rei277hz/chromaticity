"""Matched AP1 fits for the three chroma-domain Output DCTLs with limiting off."""
from dataclasses import dataclass
from functools import cached_property

import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from color_tools.color_core.output_focus import ANCHORS
from . import ap1_guard, full, full_search, slopes, stages


OUTPUT = full.EFFECTS.start + stages.OUTPUT
START_COUNT = 64
BASELINE = "full-slope-chroma-rational-off"
FOCUS = "full-focus-chroma-rational-off"
DIRECT = "full-direct-focus-chroma-rational-off"


@dataclass(frozen=True)
class OutputModel:
    variant: str
    BLACK_INDEX = full.BLACK_INDEX
    FIXED_SETTINGS = full.FIXED_SETTINGS
    gamut = "ap1"

    @property
    def family(self):
        return self.variant.removeprefix("full-").removesuffix("-off")

    @property
    def focus(self):
        return self.variant != BASELINE

    @property
    def direct(self):
        return self.variant == DIRECT

    @cached_property
    def NAMES(self):
        if self.focus:
            prefix = "direct_j" if self.direct else "focus_j"
            return (*full.NAMES[:OUTPUT + 2], "maximum_slope", "slope_shadow_ja", "slope_highlight_ja",
                    "focus_distance", *(f"{prefix}_{angle}" for angle in ANCHORS))
        return full.NAMES[:-1]

    @cached_property
    def DEFAULTS(self):
        if self.focus:
            return np.r_[full.DEFAULTS[:OUTPUT + 2], .4, 10., 985., 1., np.full(6, 50. if self.direct else 0.)]
        return full.DEFAULTS[:-1]

    @cached_property
    def bounds(self):
        if self.focus:
            low = 0. if self.direct else -100.
            return np.array([[0., 0., 0., 1., 2., .25, *([low] * 6)],
                             [2., 4., 1., 1093., 1094., 4., *([100.] * 6)]])
        return np.array([stages.LOWER[stages.OUTPUT:-1], stages.UPPER[stages.OUTPUT:-1]])

    def from_unit(self, point):
        unit = jnp.asarray(point, dtype=jnp.float64)
        if not self.focus:
            return full.from_unit(jnp.append(unit, 0.))[:-1]
        # Use the shared ordered transition parameterization for both models.
        common = full.from_unit(jnp.append(unit[:OUTPUT + 5], 0.))[:-1]
        lower, upper = self.bounds[:, 5:]
        magnitude = stages.slope_limit(common[OUTPUT]) * unit[OUTPUT + 2]
        return jnp.concatenate((common.at[OUTPUT + 2].set(magnitude),
                                lower + unit[OUTPUT + 5:] * (upper - lower)))

    def to_unit(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (len(self.NAMES),) or not np.isfinite(theta).all():
            raise ValueError(f"Expected {len(self.NAMES)} finite controls")
        if not self.focus:
            return full.to_unit(np.append(theta, 0.))[:-1]
        lower, upper = self.bounds
        output = theta[OUTPUT:]
        if np.any(output < lower) or np.any(output > upper):
            raise ValueError("Focus controls outside slider bounds")
        common = full.to_unit(np.r_[theta[:OUTPUT + 2], 0., output[3:5], 0.])[:-1]
        common[OUTPUT + 2] = stages.slope_fraction(output[0], output[2])
        return np.r_[common, (output[5:] - lower[5:]) / (upper[5:] - lower[5:])]

    def initial_points(self):
        sequence = full_search.initial_points()
        mixed = np.vstack((sequence[:32], sequence[64:96]))
        if not self.focus:
            return mixed[:, :-1]
        # Match upstream, knee, strength and both transition coordinates.
        default = self.to_unit(self.DEFAULTS)
        center = np.r_[default[OUTPUT + 2], default[OUTPUT + 5:]]
        near = qmc.Sobol(len(center), seed=full_search.SEED + 3).random_base2(5)[:30]
        wide = qmc.Sobol(len(center), seed=full_search.SEED + 4).random_base2(5)
        controls = np.vstack((center, center, np.clip(center + .24 * (near - .5), 0., 1.), wide))
        return np.hstack((mixed[:, :OUTPUT + 2], controls[:, :1], mixed[:, OUTPUT + 3:OUTPUT + 5], controls[:, 1:]))

    def apply_output(self, physical, theta):
        return slopes.output(physical, theta[OUTPUT:], focus=self.focus, direct=self.direct, gamut=self.gamut)

    def reference_output(self, physical, theta):
        return slopes.reference_output(physical, theta[OUTPUT:], focus=self.focus, direct=self.direct, gamut=self.gamut)

    def guarded_ap1(self, graded_ap1, theta, black_j=None, *, limit_to_gamut=True):
        physical = full.physical_chart(graded_ap1, theta, black_j)
        return ap1_guard.decode(self.apply_output(physical, theta))

    def reference_guarded_ap1(self, graded_ap1, theta):
        self.to_unit(theta)
        physical = full.reference_physical_chart(graded_ap1, theta)
        return ap1_guard.reference_decode(self.reference_output(physical, theta))


MODELS = {name: OutputModel(name) for name in (BASELINE, FOCUS, DIRECT)}
