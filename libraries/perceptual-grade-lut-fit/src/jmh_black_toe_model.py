"""Black Level and Toe in JMh. The low input controls the slope at black."""
from dataclasses import dataclass
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from . import alt_tone, jmh_controls as mc, jmh_duo_model as brightness, jmh_shadow as sh, ok_model

IDS = brightness.IDS
LEVEL = brightness.LEVEL
MAX_LEVEL = brightness.MAX_LEVEL
black = brightness.black
black_endpoint = brightness.black_endpoint

# Moving the low input x sets the initial slope y/x. Round 002 holds
# F=d-q*g(u) constant along a Toe edit. The last four rules let F vary
# smoothly with u to test whether Toe can take on a broader shadow lift.
# Parameters are the offset type, q, F falloff width and optional lift boost.
LAWS = {
    "secant": (True, .875, None, False),
    "bounded": (False, .875, None, False),
    "chord": (False, 0., None, False),
    "arc": (True, .875, .0625, False),
    "wide": (True, .875, .125, False),
    "soft": (False, .875, .125, False),
    "lift": (False, .875, .125, True),
}
TOE_IDS = tuple(f"toe-{law}-{end}" for law in LAWS for end in (45, 36, 30))


def tangent(law, u, u0, xp):
    """Return low tangent in units of (Y-y)/m. At u=u0 it equals the chord."""
    secant, q, width, boost = LAWS[law]

    def offset(r):
        return q * r / (1. - r) if secant else q * r

    f = 1. / (1. - u0) - offset(u0)
    if width is not None:
        f = f * (width + u0) / (width + u)
    if boost:
        t = xp.maximum(0., (u0 - u) / (u0 + u))
        f *= 1. + t * t
    return f + offset(u)


def _curve(d, x, m, peak, M, W, xp):
    y, Y, P = d.layout[:3]
    source = xp.stack((0., x, m, 100., peak))
    target = xp.asarray((0., y, Y, 100., P))
    rates = xp.diff(target) / xp.diff(source)
    u0 = y / Y
    low = (Y - y) / m * tangent(d.law, x / m, u0, xp)
    # Use the same proportional neutral input and fixed Midtones tangent as Study 004.
    mid = mc._harmonic((1. - u0) * m, 100. - m, Y / m, rates[2])
    white = xp.sqrt(rates[2] * rates[3]) * xp.exp2(W)
    slopes = xp.stack((rates[0], low, mid * xp.exp2(M), white, rates[3]))
    return source, target, rates, slopes


@dataclass(frozen=True)
class ToeDesign(sh.Design):
    law: str
    endpoint: int

    def tone_curve(self, theta, target):
        x, m, peak = ok_model.neutral(theta[9:12], self.space)
        return _curve(self, x, m, peak, theta[alt_tone.FIT], theta[ok_model.CONTRAST], jnp)

    def black_endpoint(self, level):
        return black_endpoint(self, level)


@lru_cache(maxsize=None)
def design(key):
    if key not in TOE_IDS:
        return brightness.design(key)
    _, law, end = key.split("-")
    d = ToeDesign(key, "auto-tangent", "pairs", None, sh.design("current").base,
                  f"Toe · {law.title()}, {end} J Black",
                  "Toe sets the initial Tone slope. The low tangent follows automatically.", law, int(end))
    d.names_for("xyz")
    return d


def curve(d, controls):
    if not isinstance(d, ToeDesign):
        return brightness.curve(d, controls)
    m, M, limits = mc._context(controls)
    x = mc._j(mc._LOW_N * 2.**mc._checked(controls.get(sh.LOW, 0.), limits))
    peak = mc._j(mc._PEAK_N * 2.**mc._checked(controls.get("input_highlights_ev", 0.), mc._PEAK_EV))
    W = mc._checked(controls.get("white_contrast", 0.), d.limits["white_contrast"])
    mc._checked(controls.get(LEVEL, 0.), (0., MAX_LEVEL))
    return _curve(d, x, m, peak, M, W, np)
