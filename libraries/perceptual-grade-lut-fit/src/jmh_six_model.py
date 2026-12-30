"""Study 006. Color-response experiments around the unchanged Toe Lift 36 J spline."""
from dataclasses import dataclass
from functools import lru_cache

import jax.numpy as jnp

from . import b02_color, control_appearance, jmh_black_toe_model as toe, ok_model, pg01_model, stages

BASE = "toe-lift-36"
CONTINUOUS = "continuous"
TAILS = ("tail-pivot", "tail-wide")


def tail(radius, pivot, gain, contrast, width, offset, inverse):
    """An unbounded continuation of the original upper M branch with slope tending to 1.

    Apart from the join coordinate, operate in units of the white pivot. For
    x>=0 the derivative of z=x+(g-1)x/(1+x) is 1+(g-1)/(1+x)^2>0.
    Select the positive root of x²+(g-z)x-z=0 without subtractive cancellation.
    """
    g = gain * contrast
    start = pivot + offset
    end = gain * pivot + g * offset
    if inverse:
        z = jnp.maximum(radius - end, 0.) / width
        b = g - z
        root = jnp.hypot(b, 2. * jnp.sqrt(z))
        x = jnp.where(b >= 0., 2. * z / stages._denominator(root + b), .5 * (root - b))
        return radius > end, start + width * x
    x = jnp.maximum(radius - start, 0.) / width
    return radius > start, end + width * (x + (g - 1.) * (x / (1. + x)))


@dataclass(frozen=True)
class Design(toe.ToeDesign):
    @staticmethod
    def density(law, anchors, i, t):
        """Evaluate both half-segments relative to their common midpoint.

        Separate float32 evaluations of t can straddle 0.5 under fusion.
        Never select a table interval independently of its local coordinate.
        """
        if law != ("linear", "knots", "fixed"):
            raise ValueError("Expected the PG piecewise linear density law")
        gains = 1. + .01 * anchors[:, 1]
        right = jnp.roll(gains, -1)
        center = (jnp.sqrt(gains * right) * jnp.exp2(anchors[:, 3]))[i]
        x = 2. * t - 1.
        return center + jnp.maximum(-x, 0.) * (gains[i] - center) + jnp.maximum(x, 0.) * (right[i] - center)

    def regional_saturation(self, points, regional, inverse):
        if self.key == "stable":
            return ok_model._native_regional(points, regional, inverse)
        # Signed JMh has a whole chromatic plane at J=0. Both limits use
        # the shadow gain, even when rounding landed exactly on this plane.
        stops = b02_color.amount(jnp.abs(points[..., 0]), regional)
        gain = jnp.exp2(-stops if inverse else stops)
        return jnp.concatenate((points[..., :1], points[..., 1:] * gain[..., None]), axis=-1)

    def global_saturation(self, theta, points, pivot, inverse):
        original = pg01_model._global_saturation(theta, points, pivot, inverse)
        if self.key not in TAILS:
            return original
        ab = points[..., 1:]
        radius = stages._chroma(ab)
        width = 100. * pivot
        use, result = tail(radius, jnp.abs(points[..., 0]) * pivot,
                           jnp.exp2(theta[control_appearance.PIVOT]), theta[control_appearance.CONTRAST],
                           width, width if self.key == "tail-wide" else 0., inverse)
        moved = ab * (result / stages._denominator(radius))[..., None]
        return jnp.concatenate((points[..., :1], jnp.where(use[..., None], moved, original[..., 1:])), axis=-1)


@lru_cache(maxsize=None)
def design(key):
    if key == BASE:
        return toe.design(BASE)
    names = {"stable": "Stable Warp", CONTINUOUS: "Continuous shadow gain", "tail-pivot": "Continuation at pivot",
             "tail-wide": "Continuation above pivot"}
    if key not in names:
        raise ValueError(f"Unknown Study 006 design {key}")
    d = toe.design(BASE)
    return Design(key, d.tone, d.tint, d.fraction, d.base, names[key], d.description, d.law, d.endpoint)
