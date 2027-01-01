"""Integer check of both sides of every decoded PG 0.1.3 table cell.

Bounds concern real interpolation of the stored binary numbers. Pixel rounding
and accuracy of the RGB approximation are separate empirical measurements.
"""
from fractions import Fraction

import numpy as np

from . import b16_cone as grid, pg013_gamut_rays as rays, pg013_spec as spec


SCALE = 10**9


def _integers(a):
    # All row coordinates and decoded FP32 coefficients are dyadic.
    denom = max(float(x).as_integer_ratio()[1] for x in a.flat)
    return np.vectorize(int, otypes=[object])(a * denom), denom


def _domain(table, shipping):
    data, unit = _integers(table)
    end = Fraction(rays.MAX_U)
    if not shipping:
        rows = np.arange(len(table), dtype=object) * end.numerator
        return data, unit, rows, (len(table) - 1) * end.denominator
    original = grid._response_grid(1)
    n = int(np.searchsorted(original, float(end)))
    step = (end - Fraction(original[n - 1])) / (Fraction(original[n]) - Fraction(original[n - 1]))
    last = data[n - 1] * step.denominator + step.numerator * (data[n] - data[n - 1])
    rows, denom = _integers(np.r_[original[:n], float(end)])
    return np.vstack((data[:n] * step.denominator, last)), unit * step.denominator, rows, denom


def _cubic(a, b, c):
    # Direct expansion is independent of the optimizer's sparse linear forms.
    result = [0] * 4
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                result[i + j + k] += a[i] * b[j] * c[k]
    return np.stack(result)


def _log_two_upper():
    # ln(2) = 2 atanh(1/3). Bound the omitted positive terms by a geometric series.
    partial = sum(Fraction(2, (2*k+1) * 3**(2*k+1)) for k in range(12))
    upper = partial + Fraction(2, 25 * 3**25) * Fraction(9, 8)
    return -(-upper.numerator * SCALE // upper.denominator)


def bounds(table, shipping):
    data, unit, row, denom = _domain(table, shipping)
    count = (data.shape[1] - 3) // 3
    start = data[:, :3]
    stop = np.column_stack((start[:, 1:], start[:, 0] + 360 * unit))
    h = (count * start[..., None] + (stop - start)[..., None] * np.arange(count, dtype=object))
    hue = np.column_stack((h.reshape(len(data), -1), count * (start[:, 0] + 360 * unit)))
    values = np.column_stack((data[:, 3:], data[:, 3]))
    if values.min() <= 0 or np.diff(hue, axis=1).min() <= 0 or np.diff(row).min() <= 0:
        raise ValueError("Invalid interpolation cell")

    def pair(a):
        return a[:-1], a[1:]

    gamma_n, gamma_d = spec.GAMMA.as_integer_ratio()
    u = row[:, None]
    delta = np.diff(u, axis=0)
    width = pair(np.diff(hue, axis=1))
    diff = pair(np.diff(values, axis=1))
    extrema = []
    for edge in (slice(None, -1), slice(1, None)):
        knot = pair(values[:, edge])
        shift = np.diff(hue[:, edge], axis=0)
        slope = [(knot[1] - knot[0]) * width[i] - shift * diff[i] for i in (0, 1)]
        bottom = _cubic(knot, width, (delta, delta)) * denom
        change = _cubic(pair(u), pair(denom - u), slope)
        if bottom.min() <= 0:
            raise ValueError("Nonpositive denominator coefficient")
        num = (bottom - change) * gamma_d * SCALE
        den = bottom * gamma_n
        extrema.append(((num // den).min(), -((-num // den).min())))
    low, high = min(x[0] for x in extrema), max(x[1] for x in extrema)
    log2 = _log_two_upper()
    margins = {}
    for d in (-60, -65, -70, 100):
        worst = min(0, d * high, d * low)
        margins[str(d / 100.)] = int(SCALE + worst * log2 // (100 * SCALE))
    return dict(scale=SCALE, elasticity=[int(low), int(high)], margins=margins,
                log_two_upper=log2, cells=(len(data) - 1) * count * 3)
