"""Study-only table calibration, storage and coefficient bounds for Relative Chroma."""
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from . import b16_cone as grid, pg013_gamut_rays as rays, pg013_spec as spec


LAYOUTS = {"fp32": 96, "reduced": 36, "packed": 72}
DENSITIES = (-.6, -.65, -.7, 1.)
MARGIN = .05
LIMIT = 48 * 1024


def _cell(table, hue, u, xp):
    # The last row extends as a constant M/r ratio, without clipping J or M.
    y = xp.minimum(1., u / rays.MAX_U) * grid.INTERVALS
    j = xp.minimum(y.astype(xp.int32), grid.INTERVALS - 1)
    fy = y - j
    def mix(col):
        return table[j, col] + fy * (table[j + 1, col] - table[j, col])
    red, green, blue = mix(0), mix(1), mix(2)
    h = xp.mod(hue - red, 360.) + red
    start = xp.where(h < green, red, xp.where(h < blue, green, blue))
    end = xp.where(h < green, green, xp.where(h < blue, blue, red + 360.))
    sector = xp.where(h < green, 0, xp.where(h < blue, 1, 2))
    count = (table.shape[1] - 3) // 3
    x = count * (sector + (h - start) / (end - start))
    i = xp.minimum(x.astype(xp.int32), 3 * count - 1)
    return j, fy, i, x - i


def reciprocal(table, hue, u, xp=np):
    j, fy, i, fx = _cell(table, hue, u, xp)
    def mix(col):
        a = table[j, col + 3]
        return a + fy * (table[j + 1, col + 3] - a)
    left, right = mix(i), mix((i + 1) % (table.shape[1] - 3))
    return left + fx * (right - left)


def capacity(table, hue, j, xp=np, shipping=False):
    r = spec.WHITE_RESPONSE * (.01 * xp.abs(j))**(1. / spec.GAMMA)
    u = r / (r + .5)
    if shipping:
        return r * grid._ratio(table, hue, u, xp)
    return r / reciprocal(table, hue, u, xp)


def calibrate(guides, samples, count):
    """Grow the four reciprocal samples of each cell by its largest observed deficit."""
    table = np.column_stack((guides[::4].astype(np.float32), samples[::4, ::rays.SAMPLES // count] / rays.GAIN))
    if not np.all(table[:, 3:] > 0.) or not np.isfinite(table).all():
        raise ValueError("No finite positive radius at a calibration knot")
    hue = rays.angles(guides, rays.SAMPLES // 3)
    u = rays.ROWS[:, None]
    j, _, i, _ = _cell(table, hue, u, np)
    excess = samples / (rays.GAIN * reciprocal(table, hue, u)) - 1.
    cell = np.zeros((len(table) - 1, count))
    np.maximum.at(cell, (j, i), excess)
    row = np.maximum(cell, np.roll(cell, 1, axis=1))
    guard = np.maximum(np.pad(row, ((0, 1), (0, 0))), np.pad(row, ((1, 0), (0, 0))))
    table[:, 3:] *= 1.0005 + 1.25 * guard
    return table


def encode(table, layout):
    """Encode two upward-rounded unsigned 16-bit reciprocals per word."""
    if table.shape != (33, 3 + LAYOUTS[layout]):
        raise ValueError("Wrong table size")
    if layout != "packed":
        return {"table": table.astype(np.float32)}
    values = table[:, 3:]
    scale = np.nextafter(np.float32(values.max() / 65535.), np.float32(np.inf))
    codes = np.ceil(values / float(scale)).astype(np.uint32)
    codes += (codes.astype(np.float32) * scale < values).astype(np.uint32)
    if codes.min() == 0 or codes.max() > 65535:
        raise ValueError("Out-of-range packed reciprocal")
    return dict(angles=table[:, :3].astype(np.float32), scale=np.array(scale),
                words=codes[:, ::2] | (codes[:, 1::2] << 16))


def decode(data):
    if "table" in data:
        return data["table"].astype(float)
    words = data["words"]
    codes = np.stack((words & 65535, words >> 16), axis=-1).reshape(len(words), -1)
    return np.column_stack((data["angles"], codes.astype(np.float32) * data["scale"])).astype(float)


def _product(a, b, c):
    """Cubic in the nonnegative basis (1-t)^(3-i) t^i."""
    p = a[0] * b[0]
    q = a[0] * b[1] + a[1] * b[0]
    r = a[1] * b[1]
    return np.stack((p * c[0], p * c[1] + q * c[0], q * c[1] + r * c[0], r * c[1]))


def coefficients(table, positions):
    """Linear forms in four reciprocal knots, shared by the audit and the optimizer.

    At fixed row fraction, elasticity is linear fractional in angular position,
    so the extrema are on the two moving edges. Along either edge, bound the
    ratio of cubics by the coefficient ratios (all denominator weights positive).
    """
    count = table.shape[1] - 3
    hue = rays.angles(table[:, :3], count // 3)
    hue = np.column_stack((hue, hue[:, 0] + 360.))
    if not (np.diff(hue, axis=1) > 0.).all():
        raise ValueError("Degenerate sector")
    def rows(a):
        return np.stack([a[:-1], a[1:]])[..., None]
    width = rows(np.diff(hue, axis=1))
    u = rows(positions[:, None])
    step = u[1] - u[0]
    basis = np.eye(4).reshape(2, 2, 1, 1, 4)
    diff = basis[:, 1] - basis[:, 0]
    forms = []
    for edge in (0, 1):
        d = basis[:, edge]
        shift = np.diff(hue[:, edge:edge + count], axis=0)[..., None]
        # At fixed hue, a moving edge contributes -dh/dt times the angular slope.
        slope = (d[1] - d[0]) * width - shift * diff
        den = _product(d, width, (step, step))
        num = (den - _product(u, 1. - u, slope)) / spec.GAMMA
        forms.append((num, den))
    ids = np.arange(len(table) * count).reshape(len(table), count)
    pair = np.stack((ids, np.roll(ids, -1, axis=1)), axis=-1)
    index = np.concatenate((pair[:-1], pair[1:]), axis=-1)
    return (*map(np.stack, zip(*forms, strict=True)), index)


def density_range(low, high):
    margins = {str(d): min(1., 1. + math.log(2.) * d * (high if d < 0 else low)) for d in DENSITIES}
    allowed = [d for d in DENSITIES if d < 0. and min(margins[str(d)], margins["1.0"]) >= MARGIN]
    return dict(elasticity=[low, high], margins=margins,
                sufficient=[-1. / (math.log(2.) * high) if high > 0. else None,
                            -1. / (math.log(2.) * low) if low < 0. else None],
                recommended=[min(allowed), 1.] if allowed else None)


def domain(table, shipping):
    if not shipping:
        return table, rays.ROWS[::4]
    # Restrict the original interpolant exactly, including its partial final cell.
    rows = grid._response_grid(1)
    end = np.searchsorted(rows, rays.MAX_U)
    w = (rays.MAX_U - rows[end - 1]) / (rows[end] - rows[end - 1])
    last = table[end - 1] + w * (table[end] - table[end - 1])
    return np.vstack((table[:end], last)), np.r_[rows[:end], rays.MAX_U]


def audit(table, shipping=False):
    table, positions = domain(table, shipping)
    num, den, index = coefficients(table, positions)
    corners = table[:, 3:].ravel()[index]
    bottom = (den * corners).sum(axis=-1)
    if not (bottom > 0.).all():
        raise ValueError("Nonpositive reciprocal capacity")
    bounds = (num * corners).sum(axis=-1) / bottom
    def witness(k):
        side, degree, j, i = map(int, np.unravel_index(k, bounds.shape))
        h = rays.angles(table[j:j+2, :3], index.shape[1] // 3)
        return dict(row=j, column=i, side=side, coefficient=degree,
                    hue_edge=h[:, (i + side) % h.shape[1]].tolist(),
                    u=positions[j:j+2].tolist())
    return dict(density_range(float(bounds.min()), float(bounds.max())),
                cells=int(index.shape[0] * index.shape[1]),
                min_cell=witness(bounds.argmin()), max_cell=witness(bounds.argmax()))


def smooth(guides, samples, count):
    """Fit a conservative envelope and constrain its slopes in one linear program.

    Constraining individual probes avoids propagating a sharp change across
    four corners. Use a local curvature allowance between calibration probes.
    """
    if not np.all(samples > 0.):
        raise ValueError("A finite first exit is required for each calibration ray")
    target = samples * 1.0005
    for axis in (0, 1):
        extended = np.pad(samples, ((1, 1), (0, 0)), mode="edge") if axis == 0 else np.pad(
            samples, ((0, 0), (1, 1)), mode="wrap")
        bend = np.abs(np.diff(extended, n=2, axis=axis))
        if axis == 0:
            bend[[0, -1]] = 0.
        target += .25 * bend
    table = np.column_stack((guides[::4].astype(np.float32), target[::4, ::rays.SAMPLES // count]))
    num, den, index = coefficients(table, rays.ROWS[::4])
    # Allow an additional .01 of log slope for storage rounding.
    bound = (1. - MARGIN - .01) / math.log(2.)
    constraints = np.stack((num - (bound / .7) * den, -num - bound * den))
    # The unknowns are multipliers of the guarded reciprocal knots.
    values = table[:, 3:].ravel()
    a = (constraints * values[index]).reshape(-1, 4)
    a /= np.abs(a).max(axis=1, keepdims=True)
    ids = np.broadcast_to(index, constraints.shape).reshape(-1, 4)
    hue = rays.angles(guides, rays.SAMPLES // 3)
    j, fy, i, fx = _cell(table, hue, rays.ROWS[:, None], np)
    corners = index[j, i]
    weights = np.stack(((1. - fy) * (1. - fx), (1. - fy) * fx, fy * (1. - fx), fy * fx), axis=-1)
    weights *= values[corners] / target[..., None]
    # The lower bound on every unknown already satisfies the other probes.
    active = weights.sum(axis=-1) < 1. - 1.e-12
    rhs = np.r_[np.zeros(len(a)), -np.ones(active.sum())]
    a = np.vstack((a, -weights[active]))
    ids = np.vstack((ids, corners[active])).ravel()
    system = csr_matrix((a.ravel(), ids, np.arange(0, a.size + 1, 4)), shape=(len(a), len(values)))
    system.eliminate_zeros()
    result = linprog(np.ones_like(values), A_ub=system, b_ub=rhs, bounds=(1., None),
                     method="highs-ds")
    if not result.success:
        raise ValueError(f"Cannot smooth capacity: {result.message}")
    output = table.copy()
    output[:, 3:] = (values * np.maximum(result.x, 1.)).reshape(len(table), -1) / rays.GAIN
    return output
