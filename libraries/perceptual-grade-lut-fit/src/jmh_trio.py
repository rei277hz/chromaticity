"""Reversible coordinates for Black Level, Shadow Brightness and Shadow Contrast."""
import math

from . import jmh_controls as mc, jmh_joint as joint, jmh_trio_model as model

LEVEL = "merged_black_level"
DEPTH = mc.sh.DEPTH
CONTRAST = "shadow_contrast"
MID = "midtone_contrast"
BASE = "secant-0.875-0.25-pin"
AXES = ("black", "brightness", "contrast")
_ZERO = (0., 0.)
BASELINE = dict(kind="baseline", design="current")


def _poly(coeff, x):
    return x * (coeff[0] + .5 * coeff[1] * x)


def _span(coeff, a, b):
    values = [_poly(coeff, a), _poly(coeff, b)]
    if coeff[1]:
        turning = -coeff[0] / coeff[1]
        if a < turning < b:
            values.append(_poly(coeff, turning))
    return min(values), max(values)


def _crossing(u, d, e):
    """Normalized input at halfway output between the low and Midtones knots."""
    s = (d - e) * (1. - u)
    root = math.hypot(s, 2.)
    h = 2. / (2. + s + root) if s >= 0. else 1. - 2. / (2. - s + root)
    return u + (1. - u) * h


def _context(values):
    m, c, limits, u, d = joint._start(values)
    M = joint._mid(joint._mapping(BASE), m, m * u, c, inverse=True)
    # Use the displayed tangent even in the taper. This keeps the coordinate
    # independent of u and agrees with the true derivative on [-1, 2].
    e = mc._segment(mc._LOW, m, M)[2] * m / (mc._MID - mc._LOW)
    u0 = mc._LOW / m
    d0 = 3. / joint._p(u0)
    return m, M, limits, u, d, e, _crossing(u0, d0, e)


def _position(kind, b, t, m, e, p0):
    if max(abs(b), abs(t)) > 64.:
        raise ValueError("Infeasible low coordinate")
    mapping = joint._mapping(BASE)
    f0, z0 = joint._reference(mapping, m)
    z = z0 * 2.**t
    if kind != "pivot":
        return joint._root(mapping, math.sinh(math.asinh(f0) + b * math.log(2.)), z), z
    # d=e+1/(p-u)-1/(1-p), z=(u+a)d. Select the unique increasing
    # quadratic root in (0,p) where d>0, including the linear limit.
    p = p0 * 2.**-b
    if not 0. < p < 1.:
        raise ValueError("Unreachable shadow crossing")
    r = e - 1. / (1. - p)
    a, b, c = -r, r * (p - .25) + 1. + z, .25 * (r * p + 1.) - z * p
    if c >= 0.:
        raise ValueError("Nonpositive low knot")
    disc = b * b - 4. * a * c
    if disc <= 0.:
        raise ValueError("Invalid crossing discriminant")
    x = -2. * c / (b + math.sqrt(disc)) if b >= 0. else (math.sqrt(disc) - b) / (2. * a)
    if not 0. < x < p:
        raise ValueError("Low knot outside crossing")
    return x, z


def _raw(info, coords):
    level, B, C = (mc._checked(x, joint._ANY) for x in coords)
    l = mc._checked(level, (0., model.MAX_LEVEL)) / 45.
    t = C - _poly(info.get("h", _ZERO), l)
    b = B - _poly(info.get("s", _ZERO), t) - _poly(info.get("g", _ZERO), l)
    return level, b, t


def encode(info, controls):
    level = mc._checked(controls.get(LEVEL, 0.), (0., model.MAX_LEVEL))
    if info["design"] == "current":
        b, t, _ = joint.encode(BASE, controls)
        if info["kind"] == "pivot":
            _, _, _, u, d, e, p0 = _context(controls)
            b = math.log2(p0 / _crossing(u, d, e))
    else:
        b = -mc._checked(controls.get(DEPTH, 0.), mc._C)
        t = mc._checked(controls.get(CONTRAST, 0.), mc._C)
    l = level / 45.
    return (level, b + _poly(info.get("s", _ZERO), t) + _poly(info.get("g", _ZERO), l),
            t + _poly(info.get("h", _ZERO), l))


def _safe(info, start, end, context):
    """Certify the entire drag by enclosing the possible knots and tangents.

    Both analytical roots are increasing in t and decreasing in b. Splitting
    an inconclusive enclosure only tightens a safety bound, never solves the
    tone function. A path without a certificate is unavailable.
    """
    def check(left, right, depth):
        lo, hi = sorted((left[0] / 45., right[0] / 45.))
        h0, h1 = _span(info.get("h", _ZERO), lo, hi)
        t0, t1 = min(left[2], right[2]) - h1, max(left[2], right[2]) - h0
        g0, g1 = _span(info.get("g", _ZERO), lo, hi)
        f0, f1 = _span(info.get("s", _ZERO), t0, t1)
        b0, b1 = min(left[1], right[1]) - f1 - g1, max(left[1], right[1]) - f0 - g0
        if context is None:
            valid = max(abs(t0), abs(t1), abs(b0), abs(b1)) <= 3. + 1.e-11
        else:
            m, _, limits, _, _, e, p0 = context
            try:
                u0, z0 = _position(info["kind"], b1, t0, m, e, p0)
                u1, z1 = _position(info["kind"], b0, t1, m, e, p0)
                bound = [mc._j(mc._LOW_N * 2.**ev) / m for ev in limits]
                # p(u)/(u+a) has exactly one positive stationary point.
                peak = math.sqrt(.25**2 + (.5 * joint._V - 1.) / (joint._V + 1.)) - .25
                rates = [joint._p(u) / (3. * (u + .25)) for u in (u0, u1, min(u1, max(peak, u0)))]
                valid = (bound[0] - 1.e-12 <= u0 <= u1 + 1.e-12 and u1 <= bound[1] + 1.e-12
                         and z0 * min(rates) >= .125 - 1.e-12 and z1 * max(rates) <= 8. + 1.e-12)
            except ValueError:
                valid = False
        if valid:
            return
        if depth == 0:
            raise ValueError("Drag crosses an unavailable interval")
        midpoint = tuple((x + y) * .5 for x, y in zip(left, right, strict=True))
        check(left, midpoint, depth - 1)
        check(midpoint, right, depth - 1)

    check(start, end, 8)


def decode(info, controls, coordinates, *, check_path=True):
    """Move any subset of the displayed coordinates at fixed displayed Midtone Contrast."""
    level, b, t = _raw(info, coordinates)
    context = None
    if info["design"] == "current":
        context = _context(controls)
        m, M, limits, _, _, e, p0 = context
        u, z = _position(info["kind"], b, t, m, e, p0)
        if b == t == 0.:
            updated = controls | {mc.sh.LOW: 0., CONTRAST: 0., MID: M}
        else:
            updated = joint._updated(joint._mapping(BASE), controls, m, limits, u, z / (u + .25), M)
    else:
        updated = controls | {DEPTH: mc._checked(-b, mc._C), CONTRAST: mc._checked(t, mc._C)}
    if check_path:
        _safe(info, encode(info, controls), coordinates, context)
    return updated | {LEVEL: level}


def curve(info, controls):
    return model.curve(model.design(info["design"]), controls)


def black_endpoint(info, controls):
    d = model.design(info["design"])
    return 45. if d.key == "current" else d.black_endpoint(controls.get(LEVEL, 0.))


def black(info, controls, j):
    return model.black(model.design(info["design"]), j, controls.get(LEVEL, 0.))


def pivot(info, controls):
    if info["kind"] == "baseline":
        return None
    if info["design"] != "current":
        return curve(info, controls)[0][-4]
    if info["kind"] == "pivot":
        m, _, _, u, d, e, _ = _context(controls)
        return m * _crossing(u, d, e)
    # Recover the one actual crossing of the infinitesimal contrast response.
    import numpy as np
    from . import jmh_control_study as study

    a = list(encode(info, controls))
    m = mc._context(controls)[0]
    grid = np.linspace(0., m, 513)[1:-1]
    start = study.tone(grid, curve(info, controls))
    for sign in (1., -1.):
        try:
            moved = decode(info, controls, (*a[:2], a[2] + sign * 1.e-5), check_path=False)
        except ValueError:
            continue
        delta = sign * (study.tone(grid, curve(info, moved)) - start)
        edges = np.flatnonzero((delta[:-1] < 0.) & (delta[1:] >= 0.))
        if len(edges) == 1:
            i = edges[0]
            return float(grid[i] - delta[i] * (grid[i + 1] - grid[i]) / (delta[i + 1] - delta[i]))
        break
    return None


def bounds(info, controls):
    """Return conservative connected preview ranges from a grid of certified drags."""
    start = list(encode(info, controls))
    result = []
    for i, step in enumerate((.5, .0625, .0625)):
        limits = []
        for sign in (-1., 1.):
            last = start[i]
            for count in range(1, 129):
                point = start.copy()
                point[i] += sign * step * count
                if i == 0:
                    point[i] = min(model.MAX_LEVEL, max(0., point[i]))
                try:
                    decode(info, controls, point)
                except ValueError:
                    break
                last = point[i]
                if i == 0 and last in (0., model.MAX_LEVEL):
                    break
            limits.append(last)
        result.append(tuple(limits))
    return result
