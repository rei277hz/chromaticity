"""Joint shadow coordinates for the frozen JMh spline. All inverses are algebraic."""
import math
from typing import NamedTuple

from . import jmh_controls as mc


class _Map(NamedTuple):
    family: str
    q: float
    a: float
    pin: bool


_MAPS = {
    f"{family}-{q:g}-{a:g}-{'pin' if pin else 'free'}": _Map(family, q, a, pin)
    for family in ("bounded", "secant")
    for q in (i / 8 for i in range(9))
    if q or family == "bounded"
    for a in (0., 1. / 16., .25)
    for pin in (False, True)
}
IDS = tuple(_MAPS)
_Y = mc._LOW
_V = (mc._MID - _Y) / _Y
_LN2 = math.log(2.)
_MID = "midtone_contrast"
_ANY = (-math.inf, math.inf)


def _mapping(key):
    if key not in _MAPS:
        raise ValueError(f"Unknown joint shadow map {key}")
    return _MAPS[key]


def info(key):
    return _mapping(key)._asdict()


def label(key):
    family, q, a, pin = _mapping(key)
    return f"{family.title()} · q={q:g}, a={a:g} · {'pinned' if pin else 'free'}"


def _p(u):
    """The harmonic low tangent is 3/p in units of Δ/m."""
    return 1. + u * (2. * _V - (_V + 1.) * u)


def _offset(model, u):
    return model.q * u / (1. - u) if model.family == "secant" else model.q * u


def _axes(model, u, d):
    return d - _offset(model, u), (u + model.a) * d


def _reference(model, mid):
    u = _Y / mid
    return _axes(model, u, 3. / _p(u))


def _mid(model, mid, x, value, *, inverse=False):
    """Hold the Midtones tangent through the fitted region, tapering to ±3.

    Outside that region a fractional linear continuation matches value and
    unit derivative at its inner edge and fixes its outer endpoint. Swapping
    the source and destination edges gives the inverse.
    """
    value = mc._checked(value, mc._C)
    if not model.pin or x == _Y:
        return value
    k = math.log2(mc._segment(x, mid, 0.)[2] / mc._segment(_Y, mid, 0.)[2])
    if not -1. < k < 2.:
        raise ValueError("Midtone pin would cross a contrast limit")
    src, dst = (-k, 0.) if inverse else (0., -k)
    if -1. + src <= value <= 2. + src:
        return value - src + dst
    edge, limit = (-1., -3.) if value < -1. + src else (2., 3.)
    if value == limit:
        return value
    delta = value - (edge + src)
    scale = 1. / (limit - edge - dst) - 1. / (limit - edge - src)
    return mc._checked(edge + dst + delta / (1. + delta * scale), mc._C)


def _start(values):
    mid, contrast, bounds = mc._context(values)
    ev, c = mc._original(values, bounds)
    x = mc._j(mc._LOW_N * 2.**ev) if ev else _Y
    u = x / mid
    return mid, contrast, bounds, u, 3. * 2.**c / _p(u)


def encode(key, values):
    """Map the original controls to Brightness, Toe and Midtone Contrast."""
    model = _mapping(key)
    mid, contrast, _, u, d = _start(values)
    f, z = _axes(model, u, d)
    f0, z0 = _reference(model, mid)
    return ((math.asinh(f) - math.asinh(f0)) / _LN2, math.log2(z / z0),
            _mid(model, mid, mid * u, contrast, inverse=True))


def _root(model, f, z):
    """Solve (u+a)(F+q g(u))=z, taking the root with positive derivative."""
    q, a = model.q, model.a
    if model.family == "bounded":
        A, B = q, f + q * a
    else:
        A, B = q - f, f + (q - f) * a + z
    C = f * a - z
    if C >= 0. or (A == 0. and B <= 0.):
        raise ValueError("No positive shadow input")
    disc = B * B - 4. * A * C
    if disc <= 0.:
        raise ValueError("No valid shadow input")
    root = math.sqrt(disc)
    return -2. * C / (B + root) if B >= 0. else (root - B) / (2. * A)


def _path(model, u, target, d, control):
    """Reject steps that cross a forbidden tangent and re-enter the legal range."""
    if control == "brightness":
        # At fixed z, c increases with p(u)/(u+a). Its single possible
        # interior extremum is a maximum.
        a = model.a
        if 2. * _V * a <= 1.:
            return
        peak = math.sqrt(a * a + (2. * _V * a - 1.) / (_V + 1.)) - a
        at_peak = d * (u + a) / (peak + a)
    elif model.q == 0.:
        peak = _V / (_V + 1.)
        at_peak = d
    else:
        # At fixed F, (d p)' > 0 wherever d p <= 24. Even where p' < 0,
        # p >= v > 33, so (d p)' >= p/8 - 48/p > 0 for this grid.
        return
    if min(u, target) < peak < max(u, target):
        mc._checked(math.log2(at_peak * _p(peak) / 3.), mc._C)


def _updated(model, values, mid, bounds, u, d, M):
    if not 0. < u < 1. or not d > 0.:
        raise ValueError("Infeasible shadow edit")
    x = mid * u
    ev = mc._checked(math.log2(mc._n(x) / mc._LOW_N), bounds)
    c = mc._checked(math.log2(d * _p(u) / 3.), mc._C)
    return values | {mc.sh.LOW: ev, mc._CONTRAST: c, _MID: _mid(model, mid, x, M)}


def decode(key, values, b, t, M):
    """Recover original Grade settings, including physical Midtone Contrast."""
    model = _mapping(key)
    mid, _, bounds, u, d = _start(values)
    f0, z0 = _reference(model, mid)
    b, t = mc._checked(b, _ANY), mc._checked(t, _ANY)
    # The legal JMh input and contrast ranges keep both coordinates well
    # inside 64 stops. Reject unrepresentable exponentials before evaluating.
    if max(abs(b), abs(t)) > 64.:
        raise ValueError("Infeasible shadow coordinates")
    f = math.sinh(math.asinh(f0) + b * _LN2)
    z = z0 * 2.**t
    target = _root(model, f, z)
    old_b, old_t, _ = encode(key, values)
    if t == old_t:
        _path(model, u, target, d, "brightness")
    elif b == old_b:
        _path(model, u, target, d, "toe")
    if b == t == 0.:
        return values | {mc.sh.LOW: 0., mc._CONTRAST: 0., _MID: mc._checked(M, mc._C)}
    return _updated(model, values, mid, bounds, target, z / (target + model.a), M)


def matched(key, values, control, step):
    """Move x by the requested factor while keeping both other UI values fixed."""
    model = _mapping(key)
    if control not in ("brightness", "toe"):
        raise ValueError(f"Unknown shadow control {control}")
    mid, contrast, bounds, u, d = _start(values)
    step = mc._checked(step, _ANY)
    if control == "brightness":
        step = -step
    low, high = (mc._j(mc._LOW_N * 2.**ev) / mid for ev in bounds)
    step = mc._checked(step, (math.log2(low / u), math.log2(high / u)))
    target = u * 2.**step
    _path(model, u, target, d, control)
    if control == "brightness":
        changed = d * (u + model.a) / (target + model.a)
    else:
        changed = d + (_offset(model, target) - _offset(model, u))
    M = _mid(model, mid, mid * u, contrast, inverse=True)
    return _updated(model, values, mid, bounds, target, changed, M)
