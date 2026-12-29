"""B01 integrated Tone. Build the FP64 profile and both lookup directions once per grade."""
import jax
import jax.numpy as jnp
import numpy as np

from . import alt_tone, control_appearance, control_toning, stages, tone


_LIMIT = 15. / 17.
_CELLS = (1024, 1280, 512, 768, 512)
_PEAK = sum(_CELLS[:-1])


def _grid():
    # Local coordinates are independent of the movable output landmarks.
    counts = np.array(_CELLS)
    span = np.repeat(np.arange(len(counts)), counts)
    indices = np.arange(len(span)) - np.r_[0, np.cumsum(counts)][span]
    t = .5 - .5 * np.cos(np.pi * indices / counts[span])
    end = np.roll(t, -1)
    end[end == 0.] = 1.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    local = t[:, None] + .5 * (end - t)[:, None] * (1. + nodes)
    return span, t, local, weights


_SPAN, _T, _NODES, _WEIGHTS = _grid()


def _reference(source, target, fit):
    """Forward pairs and signed response of the integrated logistic reference."""
    dx, dy = jnp.diff(source), jnp.diff(target)
    base = jnp.min(dy / dx)
    width = .05 * source[-1] * jnp.exp2(-fit)
    edges = jnp.exp(source / width)
    factor = jnp.expm1(dx / width) / (1. + 1. / edges[:-1])
    x = jnp.linspace(0., source[-1], 4097)
    u = x[:, None] / width
    relative = edges * jnp.exp(-u)
    denom = 1. + relative
    windows = jnp.log1p(factor * (-jnp.expm1(-u)) / denom[:, 1:])
    # The residual is nonnegative by construction. Keep its derivative
    # at equality so the source sliders remain usable from neutral reset.
    weights = (dy - base * dx) / windows[-1]
    slope = (-jnp.expm1(-dx / width)) * (relative[:, 1:] / denom[:, 1:]) / denom[:, :-1]
    y = base * x + windows @ weights
    g = base + slope @ (weights / width)
    e = jnp.where(y > 0., x * g / stages._denominator(y), 1.)
    return y, (e**2 - 1.) / (e**2 + 1.)


def _solve_face(gram, rhs, fixed, value):
    """Solve the free equations with fixed columns moved to the RHS."""
    system = jnp.where(fixed[:, None] | fixed[None, :], jnp.eye(5), gram)
    reduced = rhs - gram @ jnp.where(fixed, value, 0.)
    return jnp.linalg.solve(system, jnp.where(fixed, value, reduced))


@jax.custom_jvp
def _project(gram, rhs):
    """Box-constrained least squares in the B-spline basis."""
    def step(state):
        count, current, fixed, _ = state
        point = _solve_face(gram, rhs, fixed, current)
        outside = (~fixed) & (jnp.abs(point) > _LIMIT)
        bound = jnp.copysign(_LIMIT, point)
        steps = (bound - current) / jnp.where(outside, point - current, 1.)
        block = jnp.argmin(jnp.where(outside, steps, jnp.inf))
        move = (current + steps[block] * (point - current)).at[block].set(bound[block])
        release = jnp.where(fixed, point * (gram @ point - rhs), 0.)
        hit = jnp.any(outside)
        done = (~hit) & (jnp.max(release) <= 1.e-12)
        active = jnp.where(hit, fixed.at[block].set(True), fixed.at[jnp.argmax(release)].set(False))
        return count + 1, jnp.where(hit, move, point), active, done

    _, result, _, done = jax.lax.while_loop(
        lambda state: (state[0] < 32) & ~state[-1], step,
        (0, jnp.zeros_like(rhs), jnp.zeros(5, dtype=bool), jnp.array(False)))
    return jnp.where(done, result, jnp.nan)


@_project.defjvp
def _project_jvp(primals, tangents):
    # On a fixed face, G_ff dc_f = (db - dG c)_f. At a switching point
    # use the derivative from the constrained side. This also differentiates
    # the Gram matrix when the output landmarks move.
    gram, rhs = primals
    dg, db = tangents
    c = _project(gram, rhs)
    dc = _solve_face(gram, db - dg @ c, jnp.abs(c) >= _LIMIT, jnp.zeros_like(c))
    return c, dc


def _profile(source, target, fit, shadow):
    y, response = _reference(source, target, fit)
    h = jnp.diff(target)
    # Clamped quadratic B-spline with zero black coefficient and five
    # free coefficients. Neighboring spans share value and physical slope.
    ratio = h[:-1] / (h[:-1] + h[1:])
    eye = jnp.eye(5)
    joins = eye[:3] + ratio[:, None] * (eye[1:4] - eye[:3])
    knots = jnp.vstack((jnp.zeros(5), joins, eye[-1]))
    t = (jnp.arange(256) + .5) / 256.
    probes = (target[:-1, None] + h[:, None] * t).ravel()
    t = t[None, :, None]
    basis = ((1. - t)**2 * knots[:-1, None] + 2. * t * (1. - t) * eye[:-1, None]
             + t**2 * knots[1:, None]).reshape((-1, 5))
    c = _project(basis.T @ basis, basis.T @ jnp.interp(probes, y, response))
    c = c.at[:2].set(jnp.tanh(jnp.arctanh(c[:2]) + .5 * np.log(2.) * shadow))
    levels = knots @ c
    a, b, end = levels[:-1], c[:-1], levels[1:]
    visible = jnp.stack((a, 2. * (b - a), a - 2. * b + end, jnp.zeros(4)), axis=1)
    p = levels[-1]
    slope = 2. * (p - b[-1]) / h[-1]
    width = .25 * target[-1]
    width = jnp.where(width * jnp.abs(slope) > 1. - jnp.abs(p),
                      (1. - jnp.abs(p)) / stages._denominator(jnp.abs(slope)), width)
    d = width * slope
    shoulder = jnp.array([p, d, -3. * p - 2. * d, 2. * p + d])
    return jnp.r_[target, target[-1] + width], jnp.vstack((visible, shoulder))


def _table(bounds, coeffs, peak):
    """Integrate d log(x/y) outwards from the fixed Highlights pair."""
    y = jnp.r_[bounds[_SPAN] + _T * jnp.diff(bounds)[_SPAN], bounds[-1]]
    a, b, c, d = coeffs[_SPAN].T
    response = jnp.r_[a + _T * (b + _T * (c + _T * d)), 0.]
    half = .5 * jnp.diff(y)
    v = y[:-1, None] + jnp.diff(bounds)[_SPAN, None] * (_NODES - _T[:, None])
    a, b, c, d = (k[:, None] for k in (a, b, c, d))
    s = a + _NODES * (b + _NODES * (c + _NODES * d))
    r = jnp.sqrt((1. - s) / (1. + s))
    integral = half * ((-2. * s / ((1. + s) * (1. + r) * v)) @ _WEIGHTS)
    delta = jnp.concatenate((-jnp.cumsum(integral[:_PEAK][::-1])[::-1],
                             jnp.zeros(1), jnp.cumsum(integral[_PEAK:])))
    scale = (peak / bounds[-2]) * jnp.exp(delta)
    x = (scale * y).at[_PEAK].set(peak)
    reciprocal = jnp.sqrt((1. - response) / (1. + response)) * scale
    return x, y, 1. / reciprocal, reciprocal


def prepare(theta, target):
    """Prepare the output profile and paired Hermite samples in physical H–K units."""
    source = alt_tone.landmarks_j((), theta)[1]
    bounds, coeffs = _profile(source, jnp.asarray(target), theta[alt_tone.FIT], theta[alt_tone.SHADOW])
    return bounds, coeffs, _table(bounds, coeffs, source[-1])


def edges(prepared):
    return prepared[0]


def coefficients(prepared):
    return prepared[1]


def amount(y, prepared):
    """Signed saturation stops per stop of Follow at output brightness y."""
    bounds, coeffs, _ = prepared
    i = jnp.searchsorted(bounds[1:-1], y, side="right", method="compare_all")
    t = (jnp.minimum(y, bounds[-1]) - bounds[i]) / jnp.diff(bounds)[i]
    a, b, c, d = jnp.moveaxis(coeffs[i], -1, 0)
    return jnp.where(y >= bounds[-1], 0., a + t * (b + t * (c + t * d)))


def remap(h, prepared, *, inverse=False):
    x, y, slope, reciprocal = prepared[2]
    if inverse:
        x, y, slope = y, x, reciprocal
    # Use a fixed-depth search and the right-hand interval at every knot.
    # Avoid clipping interior t=0 or t=1, where clip would halve the JVP.
    i = jnp.zeros_like(h, dtype=jnp.int32)
    for bit in range(11, -1, -1):
        k = i + (1 << bit)
        i = jnp.where(h < x[k], i, k)
    dx = x[i + 1] - x[i]
    dy = y[i + 1] - y[i]
    t = (jnp.minimum(h, x[-1]) - x[i]) / dx
    u = 1. - t
    value = y[i] + t * (t * (3. - 2. * t) * dy + u * dx * (u * slope[i] - t * slope[i + 1]))
    return jnp.where(h >= x[-1], y[-1] + (h - x[-1]) * slope[-1], value)


def apply(theta, points, prepared, *, inverse=False):
    h = control_toning.brightness(points)
    mapped = remap(h, prepared, inverse=inverse)
    follow = theta[control_appearance.FOLLOW]
    stops = (-follow if inverse else follow) * amount(h if inverse else mapped, prepared)
    ab = points[..., 1:] * jnp.exp2(stops)[..., None]
    gain = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(ab), stages._denominator(mapped), h == 0.)
    return jnp.concatenate((points[..., :1], ab), axis=-1) * gain[..., None]
