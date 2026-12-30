"""Shadow alternatives for rounded PG 0.1 JMh. All changes precede forward Output."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from importlib.resources import files
import json
from typing import Optional

import jax.numpy as jnp
import numpy as np

from . import alt_tone, alt_toning, ok_model, pg01_fixtures, pg01_reference, pg01_spec as spec

LOW = "input_low_midtones_ev"
DEPTH = "shadow_depth"
SHADOWS = ("toning_shadows_a", "toning_shadows_b")
LOW_TINT = ("toning_low_midtones_a", "toning_low_midtones_b")
RAISED = {"t10": -10., "t8p5": -8.5, "t7": -7., "t5": -5.}
DEPTHS = {"d125": .125, "d25": .25, "d375": .375, "d50": .5}
SHADOW_EV = {"s12": -12., "s10": -10., "s9p5": -9.5, "s8": -8., "s7": -7.}
LOW_EV = {"l4p25": -4.25, "l3p5": -3.5}
MERGED = {"m9p5": -9.5, "m8": -8., "m7": -7., "m6": -6., "m5": -5., "m4p25": -4.25}
TONES = (*RAISED, "auto-tangent", "auto-position", "toe", *DEPTHS)
TINTS = (*SHADOW_EV, *LOW_EV, "disabled", *MERGED)
ISOLATED = ("current", *TONES, *TINTS)
INDEX = dict(pg01_reference._INDEX, shadow_depth=9)
DEFAULTS = dict(spec.DEFAULTS, shadow_depth=0.)


@lru_cache(maxsize=1)
def frozen():
    data = json.loads(files(__package__).joinpath("pg01_jmh_rounded.json").read_bytes())
    if data["format"] != "pg01-jmh-frozen-v1" or data["model"]["space"] != "jmh":
        raise ValueError("Expected the frozen rounded PG 0.1 JMh study")
    return data


@dataclass(frozen=True)
class Design:
    key: str
    tone: str
    tint: str
    fraction: Optional[float]
    base: ok_model.Design
    name: str
    description: str

    space = "jmh"
    order = ok_model.Design.order
    linear_axes = ok_model.Design.linear_axes
    regional_indices = ok_model.Design.regional_indices
    seed = ok_model.Design.seed
    hue_gap = ok_model.Design.hue_gap
    response_reserve = ok_model.Design.response_reserve
    warp_values = staticmethod(ok_model.Design.warp_values)
    certified = staticmethod(ok_model.Design.certified)

    @property
    def layout(self):
        return self.base.layout

    @property
    def has_input(self):
        return self.tone in ("input", "auto-tangent")

    @cached_property
    def reset(self):
        theta = self.base.reset.copy()
        if self.tone == "depth":
            theta[9] = 0.
        return theta

    @cached_property
    def origin(self):
        unit = self.base.origin.copy()
        if not self.has_input:
            lo, hi = spec.SOURCE_LIMITS["midtones"]
            unit[10] = np.log(self.reset[10] / lo) / np.log(hi / lo)
            unit[9] = .5
        return unit

    @cached_property
    def limits(self):
        bounds = self.base.limits.copy()
        if not self.has_input:
            del bounds[LOW]
        if self.tone == "depth":
            bounds[DEPTH] = (-3., 3.)
        if self.tone == "auto-tangent":
            del bounds["shadow_contrast"]
        if self.tint != "pairs":
            for name in SHADOWS:
                del bounds[name]
        return bounds

    def names_for(self, mode):
        if mode not in ("aces", "xyz"):
            raise ValueError("Unknown JMh chart mode")
        return tuple(k for k in self.limits if mode == "aces" or k not in spec.OUTPUT_NAMES)

    def mask(self, mode):
        mask = np.zeros_like(self.reset, dtype=bool)
        mask[[INDEX[k] for k in self.names_for(mode)]] = True
        return mask

    def tone_curve(self, theta, target):
        if self.has_input:
            if self.tone == "auto-tangent":
                theta = theta.at[alt_tone.SHADOW].set(0.)
            return ok_model._curve(theta, target, self.space)
        mid, peak = ok_model.neutral(theta[10:12], self.space)
        contrast = jnp.exp2(theta[alt_tone.SHADOW])
        if self.tone == "toe":
            # Remove the old knot before computing widths, rates or derivatives.
            source = jnp.stack((0., mid, 100., peak))
            target = target[jnp.array([0, 2, 3, 4])]
        else:
            if self.tone == "depth":
                f = self.fraction
                odds = f * jnp.exp2(-theta[9])
                target = target.at[1].set(target[2] * odds / (1. - f + odds))
            else:
                f = target[1] / target[2]
            source = jnp.stack((0., f * mid, mid, 100., peak))
        widths = jnp.diff(source)
        rates = jnp.diff(target) / widths
        a, b = widths[-3:-1]
        tangent = 3. * (a + b) / ((a + 2. * b) / rates[-3] + (2. * a + b) / rates[-2])
        white = jnp.sqrt(rates[-2] * rates[-1]) * jnp.exp2(theta[ok_model.CONTRAST])
        start = (jnp.array([rates[0] * contrast]) if self.tone == "toe" else
                 jnp.stack((rates[0], target[2] / mid * contrast)))
        return source, target, rates, jnp.r_[start, tangent * jnp.exp2(theta[alt_tone.FIT]), white, rates[-1]]

    def tint_curve(self, theta, points, knots, inverse):
        if self.tint == "merged":
            knots = jnp.r_[knots[0], knots[2:]]
        elif self.tint == "disabled":
            theta = theta.at[alt_toning.PAIRS[0]].set(0.)
        return alt_toning.apply(("tint-smooth", "tint-linear-tail"), theta, points,
                                inverse=inverse, knots=knots, first_pair=int(self.tint == "merged"))


def components(key):
    items = key.split("+")
    if len(set(items)) != len(items) or ("current" in items and len(items) != 1):
        raise ValueError("Invalid shadow combination")
    if key == "current":
        return None, None, None
    tone = next((k for k in items if k in TONES), None)
    tint = next((k for k in items if k in (*SHADOW_EV, "disabled", *MERGED)), None)
    low = next((k for k in items if k in LOW_EV), None)
    if items != [k for k in (tone, tint, low) if k] or (low and tint and tint not in SHADOW_EV):
        raise ValueError(f"Unknown shadow design {key}")
    return tone, tint, low


@lru_cache(maxsize=None)
def design(key):
    t, s, l = components(key)
    layout = list(frozen()["model"]["layout"])
    tone = "depth" if t in DEPTHS else t if t in ("toe", "auto-position", "auto-tangent") else "input"
    tint = "merged" if s in MERGED else "disabled" if s == "disabled" else "pairs"
    labels = []
    details = []
    for i, ev, name in ((0, RAISED.get(t), "Tone low"), (3, SHADOW_EV.get(s), "Tint shadows"),
                        (4, LOW_EV.get(l), "Tint low"), (4, MERGED.get(s), "Merged tint")):
        if ev is not None:
            layout[i] = float(ok_model.neutral(spec.REFERENCE * 2.**ev, "jmh"))
            labels.append(f"{name} {ev:g} EV")
            details.append(f"{name} at {ev:g} EV relative to White.")
    if tone != "input":
        title, description = {
            "depth": (f"Depth {100. * DEPTHS.get(t, 0.):g}%", "Relative toe depth and independent local contrast."),
            "auto-position": ("Automatic position", "The first source tracks the Midtones input in J."),
            "auto-tangent": ("Automatic tangent", "The first tangent follows its neighboring secants."),
            "toe": ("Black slope", "Shadow Contrast controls the slope at black. No intermediate knot."),
        }[tone]
        labels.insert(0, title)
        details.insert(0, description)
    if tint == "disabled":
        labels.append("Shadows tint off")
        details.append("Retain the first tint knot at zero offset.")
    if tint == "merged":
        details.append("One smooth fade from black replaces both low tint pairs.")
    d = Design(key, tone, tint, DEPTHS.get(t), ok_model.design("jmh", layout),
               " + ".join(labels) or "Rounded JMh", " ".join(details) or "Original 18% grey layout.")
    # Realize host bounds before tracing a call to the fitter.
    if len(d.names_for("xyz")) != int(d.mask("xyz").sum()) or not np.isfinite(d.origin).all():
        raise ValueError("Invalid shadow slider layout")
    return d


def curve(d, theta):
    target = jnp.array([0., *d.layout[:2], 100., d.layout[2]])
    return d.tone_curve(jnp.asarray(theta), target)


def trace(d, theta, scene):
    stages = {}
    ok_model.grade(theta, scene, design=d, trace=stages)
    return stages


grade = ok_model.grade


def parameters(d, controls=None):
    edits = dict(controls or {})
    if set(edits) - d.limits.keys():
        raise ValueError("Inactive or unrecognized shadow edit")
    depth = edits.pop(DEPTH, 0.)
    if isinstance(depth, bool) or not -3. <= depth <= 3.:
        raise ValueError("Invalid Shadow Depth")
    theta = ok_model.parameters(d.base, edits)
    if d.tone == "depth":
        theta[9] = depth
    return theta


def controls(d, theta, mode):
    source = np.array(theta)
    if not d.has_input:
        source[9] = d.base.reset[9]
    values = ok_model.controls(d.base, source, mode)
    settings = values["grade"] | (values["output"] or {})
    return {k: float(theta[9]) if k == DEPTH else settings[k] for k in d.names_for(mode)}


def decode(z, active, design):
    theta = ok_model.decode(z, active, design.base)
    if design.has_input:
        return theta
    lo, hi = spec.SOURCE_LIMITS["midtones"]
    mid = lo * jnp.exp(z[10] * jnp.log(hi / lo))
    return theta.at[9].set(6. * z[9] - 3. if design.tone == "depth" else design.reset[9]).at[10].set(mid)


def mixed(d):
    values = pg01_fixtures.mixed() | pg01_fixtures.OUTPUT
    values.update(input_low_midtones_ev=-.25, input_midtones_ev=.25, shadow_depth=-.25)
    return {name: float(np.clip(values[name], *d.limits[name])) for name in d.names_for("aces")}


def compensate(controls, old_layout, new_layout):
    """Preserve the falling line everywhere above both shadow knots at a fixed low pair."""
    s, l = old_layout[3:5]
    if new_layout[4] != l:
        raise ValueError("Shadow compensation requires fixed Low Midtones")
    u = np.array([controls[k] for k in SHADOWS])
    v = np.array([controls[k] for k in LOW_TINT])
    return v + (u - v) * ((l - new_layout[3]) / (l - s))
