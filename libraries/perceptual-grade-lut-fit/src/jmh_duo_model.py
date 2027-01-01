"""Two-control shadow curves with an automatic low tangent and the original knots."""
from dataclasses import dataclass
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_tone, f9_model, jmh_controls as mc, jmh_shadow as sh
from . import jmh_trio_model as trio, ok_model

MAX_LEVEL = trio.MAX_LEVEL
LEVEL = "merged_black_level"
# blend geometrically between the chord, the secant path and the first segment slope.
LAWS = {
    "fixed": (1., 0.), "power25": (0., .25), "power375": (0., .375),
    "power50": (0., .5), "blend": (.5, .25), "learned": (1., 0.),
    "harmonic": (0., 0.),
}
IDS = tuple(f"{law}-{end}" for law in LAWS for end in (45, 30, 12))


def features(mid, level):
    return np.stack((np.log2(mc._MID / mid), level / MAX_LEVEL), axis=-1)


def _ridge(x, target):
    # Keep reset at identity, exclude an intercept, and contract the two
    # coefficients toward zero. Bound their influence outside the nine looks.
    coefficient = np.linalg.solve(x.T @ x + .25 * np.eye(2), x.T @ target)
    return np.clip(coefficient, -1., 1.)


@lru_cache(maxsize=1)
def calibration():
    """Learn only from training-fit tangents. Leave each original look out in the audit."""
    data = []
    for row in sh.frozen()["model"]["fits"]:
        v = row["controls"]
        src, _, _, slopes = mc.curve(v)
        x, mid = src[1:3]
        ratio = (x / mid) / (mc._LOW / mc._MID)
        chord = mc._MID / mid
        Z = (mc._LOW / mc._MID + .25) / (x / mid + .25)
        L = v.get(LEVEL, 0.)
        data.append(dict(grade=row["grade"], u=x / mid, chord=chord, level=L,
                         power=-float(np.log2(slopes[1] / chord) / np.log2(ratio)),
                         residual=float(np.log2(slopes[1] / (chord * Z)))))
    x = features(np.array([mc._MID / row["chord"] for row in data]), np.array([row["level"] for row in data]))
    raw = np.array([row["residual"] for row in data])
    coefficients = _ridge(x, raw)
    for i, row in enumerate(data):
        use = np.arange(len(raw)) != i
        row["predicted"] = float(x[i] @ coefficients)
        row["leave_one_out"] = float(x[i] @ _ridge(x[use], raw[use]))
    return dict(coefficients=coefficients.tolist(), fits=data)


def _curve(d, x, m, p, M, W, L, xp):
    y, Y, P = d.layout[:3]
    source = xp.stack((0., x, m, 100., p))
    target = xp.asarray((0., y, Y, 100., P))
    r = xp.diff(target) / xp.diff(source)
    if d.law == "harmonic":
        low = mc._harmonic(x, m - x, r[0], r[1])
        # A matched reproduction of the automatic tangent with E=45.
        mid = mc._harmonic(m - x, 100. - m, r[1], r[2])
    else:
        a, b = LAWS[d.law]
        u, u0 = x / m, y / Y
        low = (Y / m) * ((u0 + .25) / (u + .25))**a * (u0 / u)**b
        low *= xp.exp2(d.scale * xp.log2(Y / m) + d.gain * L / MAX_LEVEL)
        # Pin both the Midtones coordinate and its tangent when x moves.
        # Use a proportional low width to keep both reference secants positive
        # even when the input Midtones is lower than the reset low knot.
        mid = mc._harmonic((1. - u0) * m, 100. - m, Y / m, r[2])
    return source, target, r, xp.stack((r[0], low, mid * xp.exp2(M), xp.sqrt(r[2] * r[3]) * xp.exp2(W), r[3]))


@dataclass(frozen=True)
class Design(sh.Design):
    law: str
    endpoint: int
    scale: float
    gain: float
    level_scale: float

    def tone_curve(self, theta, target):
        x, mid, peak = ok_model.neutral(theta[9:12], self.space)
        return _curve(self, x, mid, peak, theta[alt_tone.FIT], theta[ok_model.CONTRAST],
                      theta[alt_black.LEVEL] * self.level_scale, jnp)

    def black_endpoint(self, level):
        return black_endpoint(self, level)


@lru_cache(maxsize=None)
def design(key):
    if key == "current":
        return sh.design(key)
    if key not in IDS:
        raise ValueError(f"Unknown two-control curve {key}")
    law, end = key.split("-")
    base = sh.design("current").base
    scale, gain = calibration()["coefficients"] if law == "learned" else (0., 0.)
    d = Design(key, "auto-tangent", "pairs", None, base, f"{law.title()}, {end} J Black",
               "Brightness moves the low input and sets the tangent automatically.", law, int(end),
               float(scale), float(gain), f9_model.lift_scale(base))
    d.names_for("xyz")
    return d


def curve(d, controls):
    if d.key == "current":
        return mc.curve(controls)
    m, M, limits = mc._context(controls)
    x = mc._j(mc._LOW_N * 2.**mc._checked(controls.get(sh.LOW, 0.), limits))
    p = mc._j(mc._PEAK_N * 2.**mc._checked(controls.get("input_highlights_ev", 0.), mc._PEAK_EV))
    white = mc._checked(controls.get("white_contrast", 0.), d.limits["white_contrast"])
    level = mc._checked(controls.get(LEVEL, 0.), (0., MAX_LEVEL))
    return _curve(d, x, m, p, M, white, level, np)


def black_endpoint(d, level):
    end = 45 if d.key == "current" else d.endpoint
    return end + (45 - end) * level / MAX_LEVEL


def black(d, j, level, inverse=False):
    return trio.black(d, j, level, inverse=inverse)
