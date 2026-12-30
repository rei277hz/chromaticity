"""Adaptive-pivot alternatives for JMh. All knots and derivatives are in native J."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math

import jax.numpy as jnp
import numpy as np

from . import alt_tone, jmh_controls as mc, jmh_shadow as sh, ok_model


IDS = tuple("-".join(parts) for parts in product(
    ("pivot", "knot"), ("125", "250", "375", "500"), ("chord", "harmonic"), ("current", "compact")))
MAX_LEVEL = mc._DATA["model"]["layout"][7] * (1. - math.sqrt(sh.spec.MIN_SLOPE))


def _spline(d, mid, peak, depth, contrast, middle, white, xp):
    """Shared NumPy probe and differentiable JAX curve. The pin uses the original neutral knot."""
    f = d.fraction
    y, Y, top = d.layout[:3]
    x = f * mid
    v = Y * f / (f + (1. - f) * xp.exp2(depth))
    left, right = v / x, (Y - v) / (mid - x)
    slope = mc._harmonic(x, mid - x, left, right) if d.harmonic else Y / mid
    slope *= xp.exp2(contrast)
    line = (100. - Y) / (100. - mid)
    tangent = mc._harmonic(mid - y, 100. - mid, (Y - y) / (mid - y), line) * xp.exp2(middle)
    end = (top - 100.) / (peak - 100.)
    source, target = [0.], [0.]
    slopes = [left]
    if d.extra:
        # The new knot samples the original rational segment at one quarter.
        # Its first segment is flatter near black, with a weighted harmonic join.
        u = x / 4.
        h = (v / 4.) / (1. + (3. / 16.) * (slope / left - 1.))
        source.append(u)
        target.append(h)
        slopes = [h / u, mc._harmonic(u, x - u, h / u, (v - h) / (x - u))]
    source = xp.stack((*source, x, mid, 100., peak))
    target = xp.stack((*target, v, Y, 100., top))
    slopes = xp.stack((*slopes, slope, tangent, xp.sqrt(line * end) * xp.exp2(white), end))
    return source, target, xp.diff(target) / xp.diff(source), slopes


@dataclass(frozen=True)
class Design(sh.Design):
    extra: bool
    harmonic: bool
    compact: bool

    def tone_curve(self, theta, target):
        mid, peak = ok_model.neutral(theta[10:12], self.space)
        return _spline(self, mid, peak, theta[9], theta[alt_tone.SHADOW], theta[alt_tone.FIT],
                       theta[ok_model.CONTRAST], jnp)

    def black_endpoint(self, level):
        # level / endpoint never exceeds MAX_LEVEL / 45, preserving the 0.1 derivative floor.
        full = self.layout[7]
        return 12. + (full - 12.) * level / MAX_LEVEL if self.compact else full


@lru_cache(maxsize=None)
def design(key):
    if key == "current":
        return sh.design(key)
    if key not in IDS:
        raise ValueError(f"Unknown unified shadow curve {key}")
    kind, position, law, falloff = key.split("-")
    f = int(position) / 1000.
    d = Design(key, "depth", "pairs", f, sh.design("current").base,
               f"{kind.title()} {f:.1%}, {law}, {falloff}", "Pivot height and local slope",
               kind == "knot", law == "harmonic", falloff == "compact")
    # Keep cached NumPy values outside the JAX trace.
    d.names_for("xyz")
    if not np.all(np.isfinite(d.origin)):
        raise ValueError("Invalid unified reset")
    return d


def curve(d, values):
    if d.key == "current":
        return mc.curve(values)
    mid, middle, _ = mc._context(values)
    peak = mc._j(mc._PEAK_N * 2.**mc._checked(values.get("input_highlights_ev", 0.), mc._PEAK_EV))
    depth, contrast, white = (mc._checked(values.get(k, 0.), d.limits[k])
                              for k in (sh.DEPTH, "shadow_contrast", "white_contrast"))
    return _spline(d, mid, peak, depth, contrast, middle, white, np)


def black(d, j, level, inverse=False):
    """NumPy equivalent of the signed rational Black map including its cubic negative extension."""
    level = mc._checked(level, (0., MAX_LEVEL))
    endpoint = d.layout[7] if d.key == "current" else d.black_endpoint(level)
    j = np.asarray(j, dtype=np.float64)
    t, b = np.clip(j / endpoint, -1., 1.), level / endpoint
    k = 2. - b
    if not inverse:
        negative = (1. + t)**2 * (1. - (2. + k) * t)
        return j + level * np.where(t >= 0., (1. - t)**2 / (1. - b * t), negative)

    # Same increasing root as warp_pipeline._negative_cubic, also regular at zero lift.
    a, c, e = b * (2. + k), 1. - b * k, b * (3. + 2. * k)
    m = (3. + 2. * k) / (3. * (2. + k))
    h = c + e * m
    delta = np.maximum(b - t, 0.)
    u = (delta - m * (c + m * (e - a * m))) / h
    w = 2. * np.sin(np.arcsin(np.clip(1.5 * np.sqrt(3. * a / h) * u, -1., 1.)) / 3.)
    x = m + u / (1. - w**2 / 3.)
    negative = -delta / (c + x * (e - a * x))
    distance = np.maximum(t - b, 0.)
    positive = distance / ((1. - b)**2 + b * distance)
    return np.where(np.abs(j) < endpoint, endpoint * np.where(t < b, negative, positive), j)
