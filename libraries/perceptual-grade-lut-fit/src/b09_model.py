"""B09. Keep S3 Tone while varying input travel, regional laws and control ranges."""
from dataclasses import dataclass
from functools import cached_property
import sys

import jax.numpy as jnp
import numpy as np

from . import alt_saturation, b06_model, b07_model, b08_model, control_appearance as app
from . import control_density, control_landmarks, f9_model, tone
from .b08_model import advance, budget, controls, decode, edit, effective_levels, grade, physical
from .b08_model import predict, prepare, render, settings
from .b09_appearance import midpoint, regional_response


_EXPANDED = ("linear-exposure", "highlights", "saturation", "contrast", "toning", "warp-exposure",
             "density", "midpoint-density", "midpoint-hue", "protection", "limit", "slope")
_SIMPLIFIED = ("midpoint-density", "midpoint-hue", "fixed-knee", "fixed-density", "shared-threshold", "fixed-limit")
_THRESHOLDS = slice(control_density.OUTPUT.start, f9_model._LIMIT)
_DISABLE = {"midpoint-density": f9_model._ANCHORS[:, 3], "midpoint-hue": f9_model._ANCHORS[:, 4],
            "fixed-knee": app.KNEE, "fixed-density": app.SLOPE,
            "shared-threshold": slice(_THRESHOLDS.start + 1, _THRESHOLDS.stop),
            "fixed-limit": control_density.OUTPUT}


@dataclass(frozen=True)
class Design(b08_model.Design):
    saturation: tuple = (.13, .50, .63, .90, 1.)
    ending: str = "peak"
    full_span: bool = True
    source_floor: float = .01
    expanded_ranges: tuple = ()
    kappa: tuple = (0., 0.)
    authority: tuple = (.9, .9)
    fade: float = .10
    simplified: tuple = ()
    global_id: str = "base"
    compression_id: str = "base"

    regional_response = regional_response

    def __post_init__(self):
        for key in ("expanded_ranges", "simplified", "kappa", "authority"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        for keys, options in ((self.expanded_ranges, _EXPANDED), (self.simplified, _SIMPLIFIED)):
            if len(set(keys)) != len(keys) or set(keys) - set(options):
                raise ValueError("Invalid B09 range or simplification")
        if (not 0. < self.source_floor <= tone.LOWER[0] or not .05 <= self.fade <= .25
                or self.global_id not in ("base", "gain-low", "gain-high")
                or self.compression_id not in ("base", "rational", "root")
                or any(self.odds) or self.crossover or len(self.kappa) != 2 or len(self.authority) != 2):
            raise ValueError("Invalid B09 model")
        # The full map has min derivative 1 - |d|/(1 + κ|d|).
        # A fade interpolates it with identity. Both denominators must stay positive.
        for k, a in zip(self.kappa, self.authority, strict=True):
            if k not in (0., .5, .75) or not (a > 0. and k * a < 1. and (1. - k) * a < 1.):
                raise ValueError("Noninvertible B09 regional saturation law")
        super().__post_init__()

    @property
    def key(self):
        return f"B09-{self.seed:03d}"

    @property
    def ranges(self):
        return super().ranges + self.expanded_ranges

    def fields(self):
        return dict(super().fields(), source_floor=self.source_floor, expanded_ranges=list(self.expanded_ranges),
                    kappa=list(self.kappa), authority=list(self.authority), fade=self.fade,
                    simplified=list(self.simplified), global_id=self.global_id, compression_id=self.compression_id)

    def names(self):
        names = list(super().names())
        if self.global_id != "base":
            names[app.CONTRAST] = "muted_stops" if self.global_id == "gain-low" else "vivid_stops"
        if self.compression_id != "base":
            names[app.STRENGTH] = "chroma_compression_strength"
        if "shared-threshold" in self.simplified:
            names[_THRESHOLDS.start] = "output_shared_threshold"
        return tuple(names)

    def mask(self, mode):
        active = super().mask(mode)
        for key in self.simplified:
            active[_DISABLE[key]] = False
        return active

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        if self.global_id != "base":
            theta[app.CONTRAST] = 0.
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[9] = self.shadow_unit(self.reset[9])
        if self.global_id != "base":
            z[app.CONTRAST] = .5
        return z

    def shadow_unit(self, nits):
        return np.clip(np.log(nits / self.source_floor) / np.log(tone.UPPER[0] / self.source_floor), 0., 1.)

    def decode_controls(self, theta, z, active):
        indices = jnp.array(self.regional_indices)
        theta = theta.at[indices].set(jnp.asarray(self.authority) * (2. * z[indices] - 1.))
        if self.global_id != "base":
            theta = theta.at[app.CONTRAST].set(4. * z[app.CONTRAST] - 2.)
        if self.compression_id != "base":
            theta = theta.at[app.STRENGTH].set(8. * z[app.STRENGTH])
        theta = jnp.where(active, theta, self.reset)
        if "shared-threshold" in self.simplified:
            theta = theta.at[_THRESHOLDS].set(theta[_THRESHOLDS.start])
        return theta

    def _transport(self, unit, mode, base, odds):
        """Transport baseline or B08 settings in physical units, before applying the active mask."""
        z = np.array(unit, dtype=float)
        z[:-3] = f9_model.remap(z[:-3], base, self.base)
        # Holding physical Shadows fixed keeps the coupled Midtones floor identical.
        if self.source_floor != tone.LOWER[0]:
            z[9] = self.shadow_unit(tone.LOWER[0] * (tone.UPPER[0] / tone.LOWER[0])**unit[9])
        for i, a, is_odds in zip(self.regional_indices, self.authority, odds, strict=True):
            distance = 2. * unit[i] - 1.
            if is_odds:
                ratio = np.exp2(b08_model.ODDS_LIMIT * distance)
                d = 2. * (ratio - 1.) / (ratio + 1.)
            else:
                d = .9 * distance
            z[i] = .5 + .5 * d / a
        if self.global_id != "base":
            z[app.CONTRAST] = unit[app.CONTRAST]
            alt_saturation.start(("sat-" + self.global_id,), z, self.base.origin)
        if self.compression_id != "base":
            z[app.STRENGTH] **= 2
        if "fixed-knee" in self.simplified:
            cap = b06_model.density_limit(self, .95 * z[app.KNEE])
            z[app.SLOPE] = .5 + (z[app.SLOPE] - .5) * cap / b06_model.density_limit(self, .65)
        if "shared-threshold" in self.simplified:
            z[_THRESHOLDS.start] = z[_THRESHOLDS].mean()
        return np.where(self.mask(mode), np.clip(z, 0., 1.), self.origin)

    @cached_property
    def prior(self):
        """Construct matched draws in the original box, including its 10,000-nit ceiling."""
        locations = list(self.locations)
        locations[7] = min(locations[7], control_landmarks.neutral(tone.UPPER[2]))
        return b08_model.Design(locations=tuple(locations), saturation=self.saturation,
                                geometry_values=self.geometry_values, beta=self.beta)

    def start(self, mode, point):
        return self.transport(self.prior.start(mode, point), mode)

    def transport(self, unit, mode):
        """B05 matched Sobol draws use the original F9 ranges."""
        return self.from_s3(unit, mode, self.prior)

    def from_s3(self, unit, mode, source):
        z = self._transport(unit, mode, source.base, getattr(source, "odds", (False, False)))
        if source.locations[7] < self.locations[7] and unit[11] == source.origin[11]:
            z[11] = self.origin[11]
        return z


backend = b08_model.backend


def hard_clip(design, z):
    """The output limit has no effect if all effective thresholds equal one."""
    thresholds = z[_THRESHOLDS]
    if "shared-threshold" in getattr(design, "simplified", ()):
        thresholds = thresholds[:1]
    return bool(np.all(thresholds == 1.))


def entry(selection, index):
    row = selection["next"][index]
    if row["code"].startswith("B08-"):
        return b08_model.entry(selection, index)
    if row["code"].startswith("B07-"):
        return b07_model.entry(selection, index)
    design = Design.read(row["design"])
    if design.key != row["code"]:
        raise ValueError("Mismatched B09 model")
    return design.key, design, sys.modules[__name__]
