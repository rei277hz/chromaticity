"""B06. Independent edits to T12, two regional fades, and global Appearance."""
from dataclasses import dataclass, replace
from functools import cached_property
import sys

import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_saturation, alt_tone, b01_model, b02_model, b03_model, b04_model
from . import b05_model, b06_appearance, control_appearance as app, control_toning, f9_model, stages, tone
from .b02_model import advance, grade, physical, prepare, render, settings
from .b06_appearance import APPEARANCES, REGIONAL_LIMITS

TONES = ("base", "sc4", "sc5", "sc6", "high40", "black", "white", "peak",
         "no-mid", "swap-black", "swap-white", "swap-peak", "spline", "signed")
BUDGET = b05_model.BUDGET
LANES = 8
_SLOPES = {"black": 0, "white": 3, "peak": 4}
_GAIN = ("gain-low", "gain-high", "dual")
_REGIONAL = (app.FOLLOW, b02_model._BASE + 1)
_Q, _K, _D = app.STRENGTH, app.KNEE, app.SLOPE


@dataclass(frozen=True)
class Design(b03_model.Design):
    family: int = 12
    color: int = 7
    tone_id: str = "base"
    regional_id: str = "base"
    appearance_id: str = "base"

    geometry, response, skew = 0, 2, 0.
    hue_gap = b04_model.HUE_GAP

    def __post_init__(self):
        if (self.family != 12 or self.color != 7 or self.tone_id not in TONES
                or self.regional_id not in REGIONAL_LIMITS or self.appearance_id not in APPEARANCES):
            raise ValueError("Invalid B06 controls")
        self._validate()
        if np.any(np.diff(self.saturation) < np.array(self.gaps) - 1.e-12):
            raise ValueError("B06 saturation spacing violation")

    @property
    def gaps(self):
        if self.regional_id.startswith("h"):
            return (.01, .01, .01, int(self.regional_id[1:]) / 100.)
        return (.05,) * 4

    @property
    def black(self):
        return "spline" if self.tone_id in ("spline", "signed") else "rational"

    @property
    def ranges(self):
        return b01_model.FIXED.ranges + (("highlights",) if self.tone_id == "high40" else ())

    @cached_property
    def base(self):
        return replace(b01_model.FIXED, locations=self.locations, black=self.black, ranges=self.ranges)

    @property
    def limit(self):
        return REGIONAL_LIMITS[self.regional_id]

    @property
    def shadow_floor(self):
        return -int(self.tone_id[2:]) if self.tone_id.startswith("sc") else -3

    @property
    def endpoint(self):
        return _SLOPES.get(self.tone_id.removeprefix("swap-"))

    @property
    def key(self):
        return f"B06-{self.tone_id}/{self.regional_id}/{self.appearance_id}"

    def fields(self):
        return dict(super().fields(), tone_id=self.tone_id, regional_id=self.regional_id,
                    appearance_id=self.appearance_id)

    def names(self):
        names = list(super().names())
        names[_D] = "compression_density"
        if self.endpoint is not None:
            names[-1] = self.tone_id.removeprefix("swap-") + "_contrast"
        names[-3] = "saturation_pivot"
        for index, name in alt_saturation._STOPS.get("sat-" + self.appearance_id, {}).items():
            names[index] = name
        if self.appearance_id in ("root", "rational"):
            names[_Q] = "chroma_compression_strength"
        if self.appearance_id == "algebraic":
            names[_Q] = "chroma_compression_strength_squared"
        return tuple(names)

    def mask(self, mode):
        active = super().mask(mode)
        active[-1] = self.endpoint is not None
        active[alt_tone.FIT] = self.tone_id != "no-mid" and not self.tone_id.startswith("swap-")
        active[-3] = self.appearance_id == "pivot"
        active[_K] = self.appearance_id not in ("fixed-knee", "strength-only")
        active[_D] = self.appearance_id not in ("fixed-density", "strength-only")
        return active

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        if self.appearance_id in _GAIN:
            theta[app.CONTRAST] = 0.
        if self.appearance_id == "pivot":
            theta[-3] = self.locations[10]
        theta[_K] = .65
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[alt_tone.SHADOW] = -self.shadow_floor / (3. - self.shadow_floor)
        if self.appearance_id in _GAIN:
            z[app.CONTRAST] = .5
        if self.tone_id == "signed":
            z[alt_black.LEVEL] = .5
        if self.appearance_id == "pivot":
            z[-3] = (self.locations[10] - .05) / .9
        z[_K] = .65 / .95
        return z

    def transport(self, unit, mode):
        """B05 unit coordinates to this design, matching physical edits where possible."""
        z = np.array(unit, dtype=float)
        z[alt_tone.SHADOW] = (6. * (z[alt_tone.SHADOW] - .5) - self.shadow_floor) / (3. - self.shadow_floor)
        if self.tone_id == "high40":
            z[11] /= self.base.transform[0][11]
        if self.black == "spline":
            z[alt_black.LEVEL] *= f9_model._bound("rational", self.floor, 1., 0.) / f9_model._bound(
                "spline", self.floor, 1., 0.)
            if self.tone_id == "signed":
                z[alt_black.LEVEL] = .5 + .5 * z[alt_black.LEVEL]
        amount = 1.8 * (z[list(_REGIONAL)] - .5)
        if self.regional_id.startswith("odds"):
            amount = np.log2((2. + amount) / (2. - amount))
        z[list(_REGIONAL)] = .5 + .5 * amount / self.limit
        if self.appearance_id in _GAIN:
            alt_saturation.start(("sat-" + self.appearance_id,), z, self.base.origin)
        if self.appearance_id in ("algebraic", "rational", "root"):
            z[_Q] **= 4 if self.appearance_id == "algebraic" else 2
        if not self.mask(mode)[_K]:
            z[_D] = .5 + (z[_D] - .5) * stages.chroma_slope.slope_limit(.95 * z[_K])
        z[-3], z[-1] = self.origin[-3], .5
        return np.where(self.mask(mode), np.clip(z, 0., 1.), self.origin)

    def appearance_stage(self, token, theta, points, knots, prepared, *, inverse):
        if token == "F":
            return b06_appearance.regional(theta, points, knots, prepared[1], self, inverse=inverse)
        fn = b06_appearance.global_sat if token == "S" else b06_appearance.compress
        return fn(theta, points, knots, self, inverse=inverse)

    def guides(self, theta, knots, h, prepared):
        return b06_appearance.guides(theta, knots, h, prepared, self)


def controls(design, mode="xyz"):
    active = design.mask(mode)
    indices = (*b02_model._TONE[:5], len(active) - 1, alt_black.LEVEL, *_REGIONAL,
               app.PIVOT, app.CONTRAST, len(active) - 3, _Q, _K, _D)
    return tuple(i for i in indices if active[i])


def density_limit(design, knee):
    """Physical Density bound for a fitted Knee, including the F9 extension."""
    slope = stages.chroma_slope
    if "slope" in design.ranges:
        return .9 / max(.45, slope.raw_saturation(knee))
    return slope.slope_limit(knee)


def edit(design, unit, index, value):
    """Move a single slider, clipping at conditional limits before recoding its neighbor."""
    z = np.array(unit, dtype=float)
    value = np.clip(value, 0., 1.)
    if index == 9:
        lower = getattr(design, "source_floor", tone.LOWER[0])

        def shadow(t):
            return lower * (tone.UPPER[0] / lower)**t
        floor = b02_model._mid_floor(shadow(z[9]))
        mid = floor * (tone.UPPER[1] / floor)**z[10]
        cap = control_toning.nits(100. * float(tone._neutral_j(mid)) - .1)
        value = np.clip(value, 0., np.log(cap / lower) / np.log(tone.UPPER[0] / lower))
        z[10] = b02_model._mid_unit(shadow(value), mid)
    if index == _K and not getattr(design, "independent_density", False):
        slope = stages.chroma_slope
        density = (2. * z[_D] - 1.) * density_limit(design, .95 * z[_K])
        value = min(value, .9 / np.hypot(.9, slope.SATURATION_AXIS_SCALE * density) / .95)
        z[_D] = np.clip(.5 + .5 * density / density_limit(design, .95 * value), 0., 1.)
    z[index] = value
    return z


def decode(z, active, design):
    z = jnp.where(active, z, design.origin)
    theta = b02_model.decode(z, active, design)
    i = alt_tone.SHADOW
    theta = theta.at[i].set(design.shadow_floor + (3. - design.shadow_floor) * z[i])
    if design.endpoint is not None:
        theta = theta.at[-1].set(6. * (z[-1] - .5))
    if design.tone_id == "signed":
        theta = theta.at[alt_black.LEVEL].set((2. * z[alt_black.LEVEL] - 1.) * f9_model._NOMINAL_LIFT)
    if design.appearance_id == "pivot":
        theta = theta.at[-3].set(.05 + .9 * z[-3])
    if design.appearance_id in _GAIN:
        theta = alt_saturation.decode(("sat-" + design.appearance_id,), z, theta)
    if design.appearance_id in ("algebraic", "rational", "root"):
        theta = theta.at[_Q].set((64. if design.appearance_id == "algebraic" else 8.) * z[_Q])
    if hasattr(design, "decode_controls"):
        return design.decode_controls(theta, z, active)
    return jnp.where(active, theta, design.reset)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    if shapes is None:
        return b02_model.predict(theta, scene, mode=mode, design=design, knots=knots)
    return b05_model.predict(theta, scene, mode=mode, design=design, knots=knots, shapes=shapes)


class backend(b02_model.backend):
    decode = staticmethod(decode)
    predict = staticmethod(predict)


def entry(selection, index):
    row = selection["next"][index]
    design = Design.read(row["design"])
    if row["code"] != design.key:
        raise ValueError("Mismatched B06 selection")
    return design.key, design, sys.modules[__name__]
