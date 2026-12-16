"""Matched continuous full-Grade fits for the five Output DCTLs."""
from dataclasses import dataclass
from functools import cached_property

import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import ap1_guard, full, full_search, joint, slopes, stages, warp


OUTPUT = full.NAMES.index("subtractive_density")
START_COUNT = 64
FAMILIES = ("density-rational", "density-exponential", "slope-rational",
            "slope-exponential", "slope-chroma-rational")


@dataclass(frozen=True)
class OutputModel:
    family: str
    gamut: str | None
    BLACK_INDEX = full.BLACK_INDEX
    FIXED_SETTINGS = full.FIXED_SETTINGS

    @property
    def curve(self):
        return self.family.split("-")[-1]

    @property
    def uses_slope(self):
        return self.family.startswith("slope-")

    @property
    def chroma_mode(self):
        return self.family == "slope-chroma-rational"

    @cached_property
    def output_controls(self):
        # Native name, lower bound, upper bound, benchmark reset.
        if self.uses_slope:
            strength = "chroma_compression_strength" if self.chroma_mode else "saturation_compression_strength"
            controls = [
                ("slope", -.4, .4, 0.), ("saturation_knee", 0., 2., .4),
                (strength, 0., 4., 2.), ("slope_softening_knee", 0., 2., 1.),
                ("slope_shadow_ja", 1., 1093., 10.), ("slope_highlight_ja", 2., 1094., 985.),
            ]
        else:
            controls = list(zip(stages.NAMES[-4:-1], stages.LOWER[-4:-1],
                                stages.UPPER[-4:-1], stages.DEFAULTS[-4:-1], strict=True))
        if self.gamut:
            controls.append(("gamut_softness", 0., .5, 0.))
        return controls

    @cached_property
    def NAMES(self):
        return (*full.NAMES[:OUTPUT], *(row[0] for row in self.output_controls))

    @cached_property
    def DEFAULTS(self):
        return np.r_[full.DEFAULTS[:OUTPUT], [row[3] for row in self.output_controls]]

    @cached_property
    def bounds(self):
        return np.array([row[1:3] for row in self.output_controls]).T

    def from_unit(self, point):
        unit = jnp.asarray(point, dtype=jnp.float64)
        lower, upper = self.bounds
        values = unit[OUTPUT:]
        output = (1. - values) * lower + values * upper
        if self.uses_slope:
            minimum = output[4] + 1.
            output = output.at[5].set(minimum + values[5] * (upper[5] - minimum))
        effects = unit[full.WARP.stop:OUTPUT]
        return jnp.concatenate((joint.from_unit(unit[:full.WARP.start]), full.warp_from_unit(unit),
                                (1. - effects) * stages.LOWER[:-4] + effects * stages.UPPER[:-4], output))

    def to_unit(self, theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (len(self.NAMES),) or not np.isfinite(theta).all():
            raise ValueError(f"Expected {len(self.NAMES)} finite controls")
        if not warp.certified(theta[full.WARP]):
            raise ValueError("Uncertified Warp")
        warp_unit = (theta[full.WARP] - warp.LOWER) / (warp.UPPER - warp.LOWER)
        effects = theta[full.WARP.stop:OUTPUT]
        if np.any(effects < stages.LOWER[:-4]) or np.any(effects > stages.UPPER[:-4]):
            raise ValueError("Adaptance or Appearance outside slider bounds")
        output = theta[OUTPUT:]
        lower, upper = self.bounds.copy()
        if self.uses_slope:
            lower[5] = output[4] + 1.
        if np.any(output < lower) or np.any(output > upper):
            raise ValueError("Output outside slider bounds or unordered slope transitions")
        return np.concatenate((joint.to_unit(theta[:full.WARP.start]), warp_unit,
                               (effects - stages.LOWER[:-4]) / (stages.UPPER[:-4] - stages.LOWER[:-4]),
                               np.divide(output - lower, upper - lower, out=np.zeros_like(output),
                                         where=upper > lower)))

    def initial_points(self):
        sequence = full_search.initial_points()
        mixed = np.vstack((sequence[:32], sequence[64:96]))
        columns = [mixed[:, :-1]]
        if self.uses_slope:
            center = self.to_unit(self.DEFAULTS)[OUTPUT + 3:OUTPUT + 6]
            near = qmc.Sobol(3, seed=full_search.SEED + 3).random_base2(5)[:30]
            wide = qmc.Sobol(3, seed=full_search.SEED + 4).random_base2(5)
            columns.append(np.vstack((center, center, np.clip(center + .24 * (near - .5), 0., 1.), wide)))
        if self.gamut:
            columns.append(mixed[:, -1:])
        return np.hstack(columns)

    def apply_output(self, physical, theta, *, limit_to_gamut=True):
        if self.uses_slope:
            result = slopes.output(physical, theta[OUTPUT:OUTPUT + 6], self.curve, self.chroma_mode)
        else:
            effects = theta[full.EFFECTS]
            if self.gamut is None:
                effects = jnp.append(effects, 0.)
            result = stages.output(physical, effects, self.curve, limit_to_gamut=False)
        if self.gamut and limit_to_gamut:
            result = ap1_guard.soft_map(result, theta[-1], self.curve, self.gamut)
        return result

    def reference_output(self, physical, theta):
        if self.uses_slope:
            result = slopes.reference_output(physical, theta[OUTPUT:OUTPUT + 6], self.curve, self.chroma_mode)
        else:
            effects = theta[full.EFFECTS]
            if self.gamut is None:
                effects = np.append(effects, 0.)
            result = stages.reference_output(physical, effects, self.curve, limit_to_gamut=False)
        if self.gamut:
            result = ap1_guard.reference_soft_map(result, theta[-1], self.curve, self.gamut)
        return result

    def guarded_ap1(self, graded_ap1, theta, black_j=None, *, limit_to_gamut=True):
        physical = full.physical_chart(graded_ap1, theta, black_j)
        return ap1_guard.decode(self.apply_output(physical, theta, limit_to_gamut=limit_to_gamut))

    def reference_guarded_ap1(self, graded_ap1, theta):
        self.to_unit(theta)
        physical = full.reference_physical_chart(graded_ap1, theta)
        return ap1_guard.reference_decode(self.reference_output(physical, theta))


MODELS = {f"full-{family}-{gamut or 'off'}": OutputModel(family, gamut)
          for family in FAMILIES for gamut in (None, *ap1_guard.GAMUTS)}
