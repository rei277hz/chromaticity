"""Experimental T17 controls for open XYZ. Output remains B22 Original."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_tone, b02_color, b02_model, b02_tone, b15_model, b25_model
from . import b06_appearance, b10_model, control_appearance as app, control_model, f9_model, stages
from .b25_model import controls, decode


# Two otherwise inactive Grade slots. No Output parameters are shared.
TAPER, THRESHOLD = -3, -1
VARIANTS = {
    "original": (),
    "absolute": ("absolute",), "relative": ("relative",), "root": ("root",),
    "knee": ("absolute", "knee"), "relative-knee": ("relative", "knee"),
    "adaptive": ("adaptive",), "geometric": ("geometric",),
    "adaptive-taper": ("adaptive", "absolute"),
    "adaptive-knee": ("adaptive", "absolute", "knee"),
    "exposure": ("narrow",),
    "linear": ("linear",), "precision": ("precision",),
    "linear-exposure": ("linear", "narrow"), "precision-exposure": ("precision", "narrow"),
    "precision-knee": ("precision", "absolute", "knee"), "linear-knee": ("linear", "absolute", "knee"),
    "precision-root": ("precision", "root"), "linear-root": ("linear", "root"),
    "precision-adaptive": ("precision", "adaptive"),
}
PROTECT = f9_model._PROTECTION
EV = f9_model._ANCHORS[:, 0]
KNEE = .1
TAIL = .15


@dataclass(frozen=True)
class Design(b25_model.Design):
    law: str = "original"

    def __post_init__(self):
        super().__post_init__()
        if self.law not in VARIANTS:
            raise ValueError("Unknown open T17 trial")

    @property
    def key(self):
        return "B26-" + self.law

    @property
    def options(self):
        return VARIANTS[self.law]

    @property
    def taper(self):
        return any(v in self.options for v in ("absolute", "relative", "root"))

    @property
    def global_indices(self):
        return [app.CONTRAST, app.PIVOT] + ([TAPER] if self.taper else []) + (
            [THRESHOLD] if "knee" in self.options else [])

    @property
    def ranges(self):
        ranges = super().ranges
        if "narrow" in self.options:
            return tuple(k for k in ranges if k != "warp-exposure")
        return ranges

    def protect(self, u):
        lo, hi = b10_model._HALF
        if "linear" in self.options:
            return lo + (hi - lo) * u
        return b10_model._exp(u**2 if "precision" in self.options else u, (lo, hi))

    def warp_values(self, z):
        values = super().warp_values(z)
        values[-1] = self.protect(z[PROTECT])
        return values

    def transport_pilot(self, z):
        """Preserve B22 Warp edits across solver coordinate changes."""
        z = z.copy()
        if "narrow" in self.options:
            z[EV] = np.clip(.5 + 2. * (z[EV] - .5), 0., 1.)
        if "precision" in self.options:
            z[PROTECT] = np.sqrt(z[PROTECT])
        if "linear" in self.options:
            lo, hi = b10_model._HALF
            z[PROTECT] = (b10_model._exp(z[PROTECT], (lo, hi)) - lo) / (hi - lo)
        return z

    def fields(self):
        return dict(super().fields(), law=self.law)

    def mask(self, mode):
        active = super().mask(mode)
        active[self.global_indices] = True
        return active

    def names(self):
        names = list(super().names())
        names[TAPER], names[THRESHOLD] = "vivid_softness", "vivid_threshold"
        return tuple(names)

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[TAPER] = 0.
        theta[THRESHOLD] = KNEE
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[TAPER] = .5
        z[THRESHOLD] = KNEE / .9
        return self.transport_pilot(z)

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        if "linear" in self.options or "precision" in self.options:
            theta = theta.at[PROTECT].set(self.protect(z[PROTECT]))
        if self.taper:
            theta = theta.at[TAPER].set(1.6 * (2. * z[TAPER] - 1.))
        if "knee" in self.options:
            theta = theta.at[THRESHOLD].set(.9 * z[THRESHOLD])
        return theta


def design_from(base, law):
    return Design(**asdict(base), law=law)


def prepare(theta, target, design):
    curve = b15_model.prepare(theta, target, "T17")
    if "adaptive" not in design.options and "geometric" not in design.options:
        return curve
    source, target, rates, slopes = curve
    a, b = rates[:-1], rates[1:]
    if "adaptive" in design.options:
        # Keep the low-midtones tangent local. Couple White to the
        # Midtone edit in proportion to the bend between its two secants.
        change = jnp.abs((a - b) / (a + b))
        inner = 2. * a * b / (a + b)
        inner = inner.at[1:].multiply(jnp.exp2(theta[alt_tone.FIT] * (.25 + .75 * change[1:])))
    else:
        inner = jnp.sqrt(a * b).at[1].multiply(jnp.exp2(theta[alt_tone.FIT]))
    inner = inner.at[0].multiply(jnp.exp2(theta[alt_tone.SHADOW]))
    return source, target, rates, jnp.r_[slopes[0], inner, slopes[-1]]


def taper_gain(x, amount, scale, *, root=False, inverse=False):
    """Continue the shoulder to infinity. Negative amounts expand instead.

    For the retained tail, sqrt(y) = sqrt(x) (1+r*u)/(1+u), u=a sqrt(x/scale).
    Inverse gain is the square of the positive root of
    r*u*t² + (1-u)*t - 1 = 0 evaluated at the observed y.
    The simpler y=x/(1+u) gives t²-u*t-1=0.
    """
    s = -amount if inverse else amount
    a = jnp.where(s < 0., -s, s)
    u = a * jnp.where(x > 0., jnp.sqrt(stages._denominator(x) / stages._denominator(scale)), 0.)
    if root:
        return jnp.where(s < 0., (.5 * (u + jnp.sqrt(u**2 + 4.)))**2, 1. / (1. + u))
    # Homogeneous form keeps the seam |J_A| = 0 exact and avoids overflow.
    w = jnp.where((scale == 0.) & (a > 0.) & (x > 0.), 1., u / (1. + u))
    d = 1. - 2. * w
    rad = jnp.sqrt(d**2 + 4. * TAIL * w * (1. - w))
    inv = jnp.where(d >= 0., 2. * (1. - w) / stages._denominator(d + rad),
                    (rad - d) / stages._denominator(2. * TAIL * w))
    return jnp.where(s < 0., inv**2, (1. - (1. - TAIL) * w)**2)


def apply_taper(theta, points, d, *, inverse=False):
    if not d.taper:
        return points
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    height = jnp.abs(ja)
    start = height * stages._decode_saturation(theta[THRESHOLD])
    x = jnp.maximum(c - start, 0.)
    scale = height if "relative" in d.options else 100.
    g = taper_gain(x, theta[TAPER], scale, root="root" in d.options, inverse=inverse)
    adjusted = (jnp.minimum(c, start) + g * x) / stages._denominator(c)
    return jnp.concatenate((ja[..., None], ab * jnp.where(c > start, adjusted, 1.)[..., None]), axis=-1)


def saturation(theta, points, knots, d, *, inverse=False):
    if inverse:
        points = apply_taper(theta, points, d, inverse=True)
    points = b06_appearance.global_sat(theta, points, knots, d, inverse=inverse)
    return points if inverse else apply_taper(theta, points, d)


def grade(theta, scene, *, design, inverse=False, display=False, knots=None, shapes=None, before=False):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, knots[0], design)
    levels, peak = (design.saturation, design.regional_peak) if shapes is None else (jnp.r_[shapes[:4], 1.], shapes[4])
    regional = b02_color.prepare(theta, curve, 12, 7, levels=levels)
    regional = regional._replace(target=regional.target.at[-1].set(peak))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, 12, inverse=inverse)
        if token == "S":
            return saturation(theta, points, knots, design, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, regional), inverse=inverse)

    if before:
        theta = f9_model.settings(theta, knots, design)
        points = control_model.enter(theta, scene)
        for token in design.order.split("S")[0]:
            points = stage(token, theta, points, knots, design, inverse=False)
        return points
    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse,
                          knots=knots, stage=stage)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, shapes=shapes)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
    grade = staticmethod(grade)


Placement = Backend
