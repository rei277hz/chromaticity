"""Reversible shadow controls for the frozen JMh Tone spline.

All changes end at the two original physical sliders E and c. The pixel
evaluator and its signed analytical inverse never see the study coordinates.
"""
import math
from numbers import Real
from typing import NamedTuple

import numpy as np

from . import jmh_shadow as sh, pg01_spec as spec


_DATA = sh.frozen()
_CAL = _DATA["calibration"]
_FL, _WHITE, _GAMMA = (_CAL[k] for k in ("fl", "white_response", "gamma"))
_LOW, _MID, _PEAK = _DATA["model"]["layout"][:3]
_CONTRAST = "shadow_contrast"
_LINEAR = (.25, .375, .5, .75, 1., 1.5, 2., 2.5)
_FIXED = (.25, .5, .75, 1., 1.5, 2., 3.)
_SQUARE = (-1., 1.)
_C = spec.LIMITS[_CONTRAST]


class _Map(NamedTuple):
    kind: str
    path: str
    amount: float
    label: str


_MAPS = {
    "current": _Map("current", "tangent", 0., "Current controls"),
    "slopes": _Map("slopes", "tangent", 0., "Physical slopes"),
    **{f"crossing-{ev}": _Map("crossing", "tangent", -ev, f"Crossing at −{ev} EV")
       for ev in (8, 6, 4)},
    **{f"{kind}-{direction}-{amount:g}": _Map(kind, direction, amount,
                                               f"{kind.title()} · {direction} · {amount:g}")
       for kind, choices in (("linear", _LINEAR), ("fixed", _FIXED))
       for direction in ("input", "tangent") for amount in choices},
}
IDS = tuple(_MAPS)


def _mapping(key):
    if key not in _MAPS:
        raise ValueError(f"Unknown JMh control design {key}")
    return _MAPS[key]


def family(key):
    kind = _mapping(key).kind
    return kind if kind in ("current", "fixed") else "coupled"


def label(key):
    return _mapping(key).label


def path(key):
    """Which original slider moves with Brightness at constant Toe."""
    return _mapping(key).path


def neutral(nits):
    """NumPy form of ok_jmh.neutral, including its signed, open extension."""
    n = np.asarray(nits, dtype=np.float64)
    t = (_FL * np.abs(n) / spec.REFERENCE)**.42 / 27.13
    r = np.where(t <= 1., t / (1. + t), .25 * (1. + t))
    return np.sign(n) * 100. * (r / _WHITE)**_GAMMA


def nits(j):
    height = np.asarray(j, dtype=np.float64)
    r = _WHITE * (np.abs(height) / 100.)**(1. / _GAMMA)
    t = np.where(r <= .5, r / np.maximum(1. - r, .5), 4. * r - 1.)
    return np.sign(height) * spec.REFERENCE * (27.13 * t)**(1. / .42) / _FL


# The positive scalar Tone inputs all fall below the open extension.
def _j(n):
    t = (_FL * n / spec.REFERENCE)**.42 / 27.13
    return 100. * (t / ((1. + t) * _WHITE))**_GAMMA


def _n(j):
    r = _WHITE * (j / 100.)**(1. / _GAMMA)
    return spec.REFERENCE * (27.13 * r / (1. - r))**(1. / .42) / _FL


_LOW_N, _MID_N, _PEAK_N = map(_n, (_LOW, _MID, _PEAK))
_E_MIN = math.log2(spec.SOURCE_LIMITS["low_midtones"][0] / _LOW_N)
_MID_EV = tuple(math.log2(n / _MID_N) for n in spec.SOURCE_LIMITS["midtones"])
_PEAK_EV = tuple(math.log2(n / _PEAK_N) for n in spec.SOURCE_LIMITS["highlights"])


def _checked(value, bounds):
    """Reject blocked edits. Absorb only endpoint roundoff."""
    lo, hi = bounds
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or not lo - 1.e-12 <= value <= hi + 1.e-12):
        raise ValueError(f"Shadow edit {value} outside [{lo}, {hi}]")
    return min(hi, max(lo, float(value)))


def _context(values):
    mid = _j(_MID_N * 2.**_checked(values.get("input_midtones_ev", 0.), _MID_EV))
    contrast = _checked(values.get("midtone_contrast", 0.), spec.LIMITS["midtone_contrast"])
    high = min(spec.SOURCE_LIMITS["low_midtones"][1], _n(mid - spec.MIN_TONE_GAP))
    return mid, contrast, (_E_MIN, math.log2(high / _LOW_N))


def _original(values, bounds):
    return _checked(values.get(sh.LOW, 0.), bounds), _checked(values.get(_CONTRAST, 0.), _C)


def _harmonic(a, b, left, right):
    return 3. * (a + b) / ((a + 2. * b) / left + (2. * a + b) / right)


def _segment(x, mid, contrast):
    """Recompute both harmonic means for the moving low input."""
    width = mid - x
    r = (_MID - _LOW) / width
    h = _harmonic(x, width, _LOW / x, r)
    end = _harmonic(width, 100. - mid, r, (100. - _MID) / (100. - mid)) * 2.**contrast
    return r, h, end


def curve(values):
    """Scalar preparation for plots. The reference renderer still uses ok_model._curve."""
    mid, contrast, bounds = _context(values)
    ev, c = _original(values, bounds)
    low = _j(_LOW_N * 2.**ev)
    peak = _j(_PEAK_N * 2.**_checked(values.get("input_highlights_ev", 0.), _PEAK_EV))
    white = _checked(values.get("white_contrast", 0.), spec.LIMITS["white_contrast"])
    source = np.array([0., low, mid, 100., peak])
    target = np.array([0., _LOW, _MID, 100., _PEAK])
    rates = np.diff(target) / np.diff(source)
    _, h, end = _segment(low, mid, contrast)
    slopes = np.array([rates[0], h * 2.**c, end, math.sqrt(rates[2] * rates[3]) * 2.**white, rates[3]])
    return source, target, rates, slopes


def _unit(ev, bounds):
    left, right = -bounds[0], bounds[1]
    if ev == -left or ev == right:
        return -1. if ev == -left else 1.
    return _checked((left + right) * ev / (2. * left * right + (right - left) * ev), _SQUARE)


def _ev(u, bounds):
    left, right = -bounds[0], bounds[1]
    if u == -1. or u == 1.:
        return -left if u == -1. else right
    return 2. * left * right * u / (left + right - (right - left) * u)


def _odds(m):
    q = _j(spec.REFERENCE * 2.**m.amount)
    return (q - _LOW) / (_MID - q)


def _crossing(x, mid, segment, c, odds):
    """Invert the rational segment in w = (p−x)/(mid−p).

    At the requested output level, odds = (r w + d)/(r/w + end).
    Choose the form of the positive quadratic root without cancellation.
    """
    r, h, end = segment
    b = h * 2.**c - odds * end
    root = math.hypot(b, 2. * r * math.sqrt(odds))
    w = 2. * odds * r / (root + b) if b >= 0. else (root - b) / (2. * r)
    return x + (mid - x) * w / (1. + w)


def _physical(m, mid, contrast, toe, *, c=None, brightness=None):
    """Evaluate one physical coordinate from the other at a specified Toe."""
    x = _LOW * 2.**toe
    r, h, end = segment = _segment(x, mid, contrast)
    reference = _segment(_LOW, mid, contrast)
    if m.kind == "slopes":
        shift = math.log2(h / reference[1])
        return c + shift if c is not None else brightness - shift

    odds = _odds(m)
    n0 = _n(_crossing(_LOW, mid, reference, 0., odds))

    def level(value):
        return math.log2(n0 / _n(_crossing(x, mid, segment, value, odds)))

    if c is not None:
        return level(c)
    # The crossing becomes insensitive to c as x approaches mid. Check
    # endpoints before solving the linear equation for the knot tangent.
    low, high = map(level, _C)
    b = _checked(brightness, (low, high))
    if b == low or b == high:
        return _C[0] if b == low else _C[1]
    p = _j(n0 * 2.**-b)
    w = (p - x) / (mid - p)
    tangent = odds * (r / w + end) - r * w
    return math.log2(tangent / h)


def _depth(ev):
    return math.log2(_j(_LOW_N * 2.**ev) / _LOW) if ev else 0.


def _source(depth):
    return math.log2(_n(_LOW * 2.**depth) / _LOW_N)


def encode(key, values):
    """Represent the given original settings by (Brightness, Toe)."""
    m = _mapping(key)
    mid, contrast, bounds = _context(values)
    ev, c = _original(values, bounds)
    if m.kind == "current":
        return c, ev
    if m.kind == "linear":
        return c - m.amount * ev, ev if m.path == "tangent" else c
    if m.kind == "fixed":
        u, v = _unit(ev, bounds), c / 3.
        t = u if m.path == "tangent" else v
        s = math.tanh(m.amount * t)
        b = (v - s) / (1. - s * v) if m.path == "tangent" else (s - u) / (1. - s * u)
        return _checked(b, _SQUARE), t
    toe = _depth(ev)
    return _physical(m, mid, contrast, toe, c=c), toe


def decode(key, values, brightness, toe):
    """Recover (E, c), preserving the current Midtones and Midtone Contrast."""
    m = _mapping(key)
    mid, contrast, bounds = _context(values)
    if m.kind == "current":
        return _checked(toe, bounds), _checked(brightness, _C)
    if m.kind == "linear":
        b = _checked(brightness, (_C[0] - m.amount * bounds[1], _C[1] - m.amount * bounds[0]))
        if m.path == "tangent":
            ev = _checked(toe, bounds)
            c = b + m.amount * ev
        else:
            c = _checked(toe, _C)
            ev = (c - b) / m.amount
    elif m.kind == "fixed":
        b, t = _checked(brightness, _SQUARE), _checked(toe, _SQUARE)
        s = math.tanh(m.amount * t)
        if m.path == "tangent":
            ev, c = _ev(t, bounds), 3. * (b + s) / (1. + b * s)
        else:
            ev, c = _ev((s - b) / (1. - s * b), bounds), 3. * t
    else:
        t = _checked(toe, tuple(map(_depth, bounds)))
        b = _checked(brightness, (-math.inf, math.inf))
        ev = _source(t)
        c = _physical(m, mid, contrast, t, brightness=b) if t or b else 0.
    return _checked(ev, bounds), _checked(c, _C)


def limits(key, values):
    """Brightness limits at this Toe and Toe limits at this Brightness.

    Physical slope and crossing maps return the outer Toe range. Test each
    proposed Toe with decode because its feasible subset need not be linear.
    """
    m = _mapping(key)
    mid, contrast, bounds = _context(values)
    ev, c = _original(values, bounds)
    if m.kind == "current":
        return _C, bounds
    if m.kind == "fixed":
        return _SQUARE, _SQUARE
    if m.kind == "linear":
        k = m.amount
        b = c - k * ev
        if m.path == "tangent":
            return ((-3. - k * ev, 3. - k * ev),
                    (max(bounds[0], (-3. - b) / k), min(bounds[1], (3. - b) / k)))
        return ((c - k * bounds[1], c - k * bounds[0]),
                (max(-3., b + k * bounds[0]), min(3., b + k * bounds[1])))
    toe = _depth(ev)
    return tuple(_physical(m, mid, contrast, toe, c=v) for v in _C), tuple(map(_depth, bounds))


def matched(key, values, stops):
    """Change log2(x/y) at fixed Brightness. Positive stops deepen black."""
    m = _mapping(key)
    _, _, bounds = _context(values)
    ev, c = _original(values, bounds)
    depth = _depth(ev) + _checked(stops, (-math.inf, math.inf))
    depth = _checked(depth, tuple(map(_depth, bounds)))
    if not stops:
        return ev, c
    target = _checked(_source(depth), bounds)
    b, _ = encode(key, values)
    if m.kind == "current" or m.kind == "linear":
        toe = target if m.path == "tangent" else b + m.amount * target
    elif m.kind == "fixed":
        toe = u = _unit(target, bounds)
        if m.path == "input":
            # tanh(lambda * Toe) = (u+B)/(1+uB). At |B|=1 the input is pinned.
            if abs(b) >= 1. or abs(u) >= 1.:
                raise ValueError("No matching Toe at pinned input")
            toe = (math.atanh(u) + math.atanh(b)) / m.amount
    else:
        toe = depth
    return decode(key, values, b, toe)
