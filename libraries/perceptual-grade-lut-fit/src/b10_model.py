"""Continuous B10 layouts with a nonsingular Linear basis and independent Density."""
from dataclasses import dataclass, replace
from functools import cached_property
import sys

import jax.numpy as jnp
import numpy as np

from . import b06_model, b09_model, control_appearance as app, f9_model, linear, stages
from .b09_model import backend, controls, decode, grade, predict, render, settings


# Limits are model choices, independent of subsequent landmark rounding.
_PROTECT = f9_model._PROTECTION
_RADIUS = (.04, 2.5)
_HALF = (.008, 1.5)
_ROTATION = 90.
_SEPARATION = 50.


def _log_unit(value, bounds):
    return np.log(value / bounds[0]) / np.log(bounds[1] / bounds[0])


def _exp(unit, bounds):
    return bounds[0] * (bounds[1] / bounds[0])**unit


@dataclass(frozen=True)
class Design(b09_model.Design):
    """Keep physical matrix and compression coefficients in the pixel pipeline."""
    independent_density = True

    @property
    def key(self):
        return f"B10-{self.seed:03d}"

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[5:7] = _log_unit(1., _RADIUS)
        z[7:9] = .5
        z[_PROTECT] = _log_unit(self.reset[_PROTECT], _HALF)
        return z

    def names(self):
        names = list(super().names())
        names[7:9] = ("linear_rotation", "linear_separation_offset")
        return tuple(names)

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        # Keeping the two reference radii positive alone does not exclude
        # collinear directional columns. Rotate together and bound their difference.
        rotation = _ROTATION * (2. * z[7] - 1.)
        half = _SEPARATION * (z[8] - .5)
        theta = theta.at[5:7].set(100. * (_exp(z[5:7], _RADIUS) - 1.))
        theta = theta.at[7:9].set(jnp.stack([rotation + half, rotation - half]))
        theta = theta.at[_PROTECT].set(_exp(z[_PROTECT], _HALF))
        return jnp.where(active, theta, self.reset)

    def warp_values(self, z):
        values = super().warp_values(z)
        values[-1] = _exp(z[_PROTECT], _HALF)
        return values

    def certified(self, values, *, widths=60.):
        if not _HALF[0] - 1.e-12 <= values[-1] <= _HALF[1] + 1.e-12:
            return False
        # Neutral Protection is independent of the six angular certificates.
        return super().certified(np.r_[values[:-1], self.reset[_PROTECT]], widths=widths)

    def _linear_and_warp(self, z, source):
        z = z.copy()
        v = linear.LOWER + source[:9] * (linear.UPPER - linear.LOWER)
        z[5:7] = _log_unit(np.maximum(_RADIUS[0], 1. + v[5:7] / 100.), _RADIUS)
        z[7] = .5 + (v[7] + v[8]) / (4. * _ROTATION)
        z[8] = .5 + (v[7] - v[8]) / (2. * _SEPARATION)
        z[_PROTECT] = _log_unit(.05 + .95 * source[_PROTECT], _HALF)
        return np.clip(z, 0., 1.)

    def from_s3(self, unit, mode, source):
        return self._linear_and_warp(super().from_s3(unit, mode, source), unit)

    def warm(self, unit, mode, source):
        """Move B09-024 settings in physical units, including the coupled inputs."""
        if (source.key != "B09-024" or source.expanded_ranges or source.simplified
                or source.source_floor != self.source_floor or source.kappa != self.kappa):
            raise ValueError("Expected B09-024 as the warm reference")
        unit = np.asarray(unit)
        z = unit.copy()
        z[:-3] = f9_model.remap(unit[:-3], source.base, self.base)
        ids = list(self.regional_indices)
        z[ids] = .5 + (unit[ids] - .5) * np.asarray(source.authority) / self.authority
        z = self._linear_and_warp(z, unit)
        return np.where(self.mask(mode), z, self.origin)

    def slider_values(self, values):
        """Report common rotation, relative offset and signed fraction of safe density."""
        out = values.copy()
        out[7] = .5 * (values[7] + values[8])
        out[8] = values[7] - values[8]
        out[app.SLOPE] /= b06_model.density_limit(self, values[app.KNEE])
        return out

    def prior_side(self, i, z):
        if i == _PROTECT:
            half = _exp(z[i], _HALF)
            return "low" if half <= .050001 else "high" if half >= .999999 else None
        if i == app.SLOPE:
            knee = .95 * z[app.KNEE]
            bound = b06_model.density_limit(self, knee)
            previous = stages.chroma_slope.slope_limit(knee)
            if bound > previous and abs(2. * z[i] - 1.) * bound >= previous * (1. - 2.e-6):
                return "low" if z[i] < .5 else "high"
        return None


def physical(theta, design):
    return design.slider_values(f9_model.physical(theta, design))


def candidate(parent, seed, amount):
    if parent.key != "B09-024":
        raise ValueError("Expected the continuous B09-024 geometry")
    d = Design.read(parent.fields())
    return replace(d, seed=seed, authority=(amount, amount),
                   expanded_ranges=("saturation", "slope", "warp-exposure"))


def entry(selection, index):
    item = selection["next"][index]
    d = Design.read(item["design"])
    if d.key != item["code"]:
        raise ValueError("Mismatched B10 design")
    return d.key, d, sys.modules[__name__]
