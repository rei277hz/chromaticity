"""Shadow control layouts on the continuous B06 T12 model."""
from dataclasses import dataclass, replace
import sys

import jax.numpy as jnp
import numpy as np

from . import alt_tone, b02_color, b02_model, b05_layout, b06_model, b07_tone, control_model
from .b06_model import advance, controls, edit, grade, physical, prepare, render, settings


BUDGET = b06_model.BUDGET
PAIRS = ("split", "double", "brightness")
PIVOT = (.1, .9)
BOUNDS = {
    "current": (), "off": (), "adaptive": (),
    "local": ((.05, 1.), (.05, 1.)), "detail": (PIVOT, (.35, 1.)),
    "split": (PIVOT, PIVOT), "double": ((.15, .7), PIVOT, PIVOT),
    "brightness": (PIVOT, (.35, 1.)),
}
FAMILIES = dict(current="S0", off="off", adaptive="S1", local="S2", detail="S3",
                split="S4a", double="S4b", brightness="S5")


@dataclass(frozen=True)
class Design(b06_model.Design):
    shadow_id: str = "current"
    geometry_values: tuple = ()
    beta: float = 0.
    smooth: bool = False
    seed: int = 0

    tone_curve = b07_tone
    max_beta = 4.

    def __post_init__(self):
        super().__post_init__()
        if (self.tone_id != "base" or self.regional_id != "base" or self.appearance_id != "base"
                or self.shadow_id not in BOUNDS or not 0. <= self.beta <= self.max_beta
                or self.shadow_id in ("current", "off") and self.beta
                or self.smooth and self.shadow_id not in ("local", "detail", "split", "double")
                or type(self.smooth) is not bool or type(self.seed) is not int or self.seed < 0):
            raise ValueError("Bad B07 control layout")
        values = tuple(map(float, self.geometry_values))
        if any(not lo <= v <= hi for v, (lo, hi) in zip(values, BOUNDS[self.shadow_id], strict=True)):
            raise ValueError("B07 shadow geometry out of bounds")
        object.__setattr__(self, "geometry_values", values)

    @property
    def key(self):
        shape = "smooth" if self.smooth else "rational"
        return f"B07-{FAMILIES[self.shadow_id]}-{shape}-b{self.beta:g}-{self.seed:02d}"

    @property
    def shadow_indices(self):
        if self.shadow_id == "off":
            return ()
        return (alt_tone.SHADOW, b02_model._BASE + 2) if self.shadow_id in PAIRS else (alt_tone.SHADOW,)

    def fields(self):
        return dict(super().fields(), shadow_id=self.shadow_id, geometry_values=list(self.geometry_values),
                    beta=self.beta, smooth=self.smooth, seed=self.seed)

    def mask(self, mode):
        active = super().mask(mode)
        active[alt_tone.SHADOW] = self.shadow_id != "off"
        active[-1] = self.shadow_id in PAIRS
        return active

    def names(self):
        names = list(super().names())
        if self.shadow_id == "brightness":
            names[-1] = "shadow_brightness"
        elif self.shadow_id in PAIRS:
            names[alt_tone.SHADOW], names[-1] = "deep_shadow_contrast", "upper_shadow_contrast"
        return tuple(names)


def decode(z, active, design):
    theta = b06_model.decode(z, active, design)
    if design.shadow_id in PAIRS:
        limit = 2. if design.shadow_id == "brightness" else 3.
        theta = theta.at[-1].set(jnp.where(active[-1], limit * (2. * z[-1] - 1.), 0.))
    return theta


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    if shapes is None:
        return b02_model.predict(theta, scene, mode=mode, design=design, knots=knots)
    # The three fixed shapes and five independent saturation landmarks precede the new geometry.
    tone = b07_tone.prepare(theta, knots[0], design, shapes[8:])
    levels = shapes[3:8]
    if hasattr(design, "effective_levels"):
        levels = design.effective_levels(theta, levels)
    color = b02_color.prepare(theta, tone, design.family, design.color, levels=levels)
    result = grade(theta, scene, (tone, color), design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(result, mode)


class backend(b02_model.backend):
    decode = staticmethod(decode)
    predict = staticmethod(predict)


def entry(selection, index):
    row = selection["next"][index]
    d = Design.read(row["design"])
    if d.key != row["code"]:
        raise ValueError("Mismatched B07 selected code")
    return d.key, d, sys.modules[__name__]


class Domain:
    """Append continuously fitted pivot and width fractions to the 15 existing coordinates."""
    def __init__(self, design, **kwargs):
        self.inner = b05_layout.Domain(design, **kwargs)
        self.base = np.r_[self.inner.base, design.geometry_values]
        self.lo, self.hi = np.array(BOUNDS[design.shadow_id]).reshape(-1, 2).T

    def unit(self):
        return np.r_[self.inner.unit(), (self.base[len(self.inner.base):] - self.lo) / (self.hi - self.lo)]

    def unpack(self, unit):
        n = len(unit) - len(self.lo)
        v, jac = self.inner.unpack(unit[:n])
        geometry = np.clip(self.lo + (self.hi - self.lo) * unit[n:], self.lo, self.hi)
        full = np.zeros((len(self.base), len(unit)))
        full[:len(v), :n] = jac
        full[len(v):, n:] = np.diag(self.hi - self.lo)
        return np.r_[v, geometry], full

    def valid(self, v):
        n = len(self.inner.base)
        return (len(v) == len(self.base) and self.inner.valid(v[:n])
                and np.all((self.lo <= v[n:]) & (v[n:] <= self.hi)))


def updated(d, v):
    n = len(v) - len(d.geometry_values)
    return replace(b05_layout.updated(d, v[:n]), geometry_values=tuple(v[n:]))


def boundaries(d, **kwargs):
    names = b05_layout.boundaries(d, **kwargs)
    for i, (x, (a, b)) in enumerate(zip(d.geometry_values, BOUNDS[d.shadow_id], strict=True)):
        if min(x - a, b - x) < 1.e-6:
            names.append(f"shadow_geometry_{i}")
    return names
