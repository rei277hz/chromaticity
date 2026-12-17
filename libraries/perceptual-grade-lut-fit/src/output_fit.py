"""Matched AP1 fits for chroma-domain Output DCTLs with limiting off."""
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
DIRECT_DENSITY = "full-direct-focus-density-rational-off"
COMPARISON_VARIANTS = (DIRECT, DIRECT_DENSITY)
_DENSITY_PATH = (10., 985., 1.)  # Shadow, highlight and focus distance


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
        return self.variant in (DIRECT, DIRECT_DENSITY)

    @property
    def density(self):
        return self.variant == DIRECT_DENSITY

    @cached_property
    def NAMES(self):
        if self.density:
            return (*full.NAMES[:OUTPUT + 2], "focus_density",
                    *(f"direct_j_{angle}" for angle in ANCHORS))
        if self.focus:
            prefix = "direct_j" if self.direct else "focus_j"
            return (*full.NAMES[:OUTPUT + 2], "maximum_slope", "slope_shadow_ja", "slope_highlight_ja",
                    "focus_distance", *(f"{prefix}_{angle}" for angle in ANCHORS))
        return full.NAMES

    @cached_property
    def DEFAULTS(self):
        if self.density:
            return np.r_[full.DEFAULTS[:OUTPUT + 2], .4, np.full(6, 50.)]
        if self.focus:
            return np.r_[full.DEFAULTS[:OUTPUT + 2], .4, 10., 985., 1., np.full(6, 50. if self.direct else 0.)]
        return full.DEFAULTS

    @cached_property
    def bounds(self):
        if self.density:
            return np.array([[0., 0., 0., *([0.] * 6)], [2., 4., 1., *([100.] * 6)]])
        if self.focus:
            low = 0. if self.direct else -100.
            return np.array([[0., 0., 0., 1., 2., .25, *([low] * 6)],
                             [2., 4., 1., 1093., 1094., 4., *([100.] * 6)]])
        return np.array([stages.LOWER[stages.OUTPUT:], stages.UPPER[stages.OUTPUT:]])

    def from_unit(self, point):
        unit = jnp.asarray(point, dtype=jnp.float64)
        if self.density:
            # Decode only the shared prefix. The three trailing full-model values are discarded.
            common = full.from_unit(jnp.pad(unit[:OUTPUT + 2], (0, 3)))
            lower, upper = self.bounds[:, 2:]
            return jnp.concatenate((common[:OUTPUT + 2], lower + unit[OUTPUT + 2:] * (upper - lower)))
        if not self.focus:
            return full.from_unit(unit)
        # Use the shared ordered transition parameterization for both models.
        common = full.from_unit(unit[:OUTPUT + 5])
        lower, upper = self.bounds[:, 5:]
        magnitude = stages.slope_limit(common[OUTPUT]) * unit[OUTPUT + 2]
        return jnp.concatenate((common.at[OUTPUT + 2].set(magnitude),
                                lower + unit[OUTPUT + 5:] * (upper - lower)))

    def to_unit(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (len(self.NAMES),) or not np.isfinite(theta).all():
            raise ValueError(f"Expected {len(self.NAMES)} finite controls")
        if not self.focus:
            return full.to_unit(theta)
        lower, upper = self.bounds
        output = theta[OUTPUT:]
        if np.any(output < lower) or np.any(output > upper):
            raise ValueError("Focus controls outside slider bounds")
        if self.density:
            common = full.to_unit(np.r_[theta[:OUTPUT + 2], full.DEFAULTS[OUTPUT + 2:]])
            return np.r_[common[:OUTPUT + 2], (output[2:] - lower[2:]) / (upper[2:] - lower[2:])]
        common = full.to_unit(np.r_[theta[:OUTPUT + 2], 0., output[3:5]])
        common[OUTPUT + 2] = stages.slope_fraction(output[0], output[2])
        return np.r_[common, (output[5:] - lower[5:]) / (upper[5:] - lower[5:])]

    def initial_points(self):
        if self.density:
            direct = MODELS[DIRECT].initial_points()
            return np.hstack((direct[:, :OUTPUT + 3], direct[:, OUTPUT + 6:]))
        sequence = full_search.initial_points()
        mixed = np.vstack((sequence[:32], sequence[64:96]))
        if not self.focus:
            return mixed
        # Match upstream, knee, strength and both transition coordinates.
        default = self.to_unit(self.DEFAULTS)
        center = np.r_[default[OUTPUT + 2], default[OUTPUT + 5:]]
        near = qmc.Sobol(len(center), seed=full_search.SEED + 3).random_base2(5)[:30]
        wide = qmc.Sobol(len(center), seed=full_search.SEED + 4).random_base2(5)
        controls = np.vstack((center, center, np.clip(center + .24 * (near - .5), 0., 1.), wide))
        return np.hstack((mixed[:, :OUTPUT + 2], controls[:, :1], mixed[:, OUTPUT + 3:OUTPUT + 5], controls[:, 1:]))

    def path_controls(self, theta, xp=np):
        output = theta[OUTPUT:]
        if not self.density:
            return output
        maximum = output[2] * stages.slope_limit(output[0], xp=xp)
        return xp.concatenate((output[:2], xp.reshape(maximum, (1,)), xp.asarray(_DENSITY_PATH), output[3:]))

    def apply_output(self, physical, theta):
        return slopes.output(physical, self.path_controls(theta, jnp),
                             focus=self.focus, direct=self.direct, gamut=self.gamut)

    def reference_output(self, physical, theta):
        return slopes.reference_output(physical, self.path_controls(theta),
                                       focus=self.focus, direct=self.direct, gamut=self.gamut)

    def guarded_ap1(self, graded_ap1, theta, black_j=None, *, limit_to_gamut=True):
        physical = full.physical_chart(graded_ap1, theta, black_j)
        return ap1_guard.decode(self.apply_output(physical, theta))

    def reference_guarded_ap1(self, graded_ap1, theta):
        self.to_unit(theta)
        physical = full.reference_physical_chart(graded_ap1, theta)
        return ap1_guard.reference_decode(self.reference_output(physical, theta))


MODELS = {name: OutputModel(name) for name in (BASELINE, FOCUS, DIRECT, DIRECT_DENSITY)}
