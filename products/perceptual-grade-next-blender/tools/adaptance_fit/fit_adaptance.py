"""Deterministically fit and certify a direct Adaptance inverse approximation."""

import argparse
import heapq
import json
import math
from pathlib import Path

import numpy as np


Q_DERIVATIVE_MINIMUM = math.nextafter(math.sqrt(0.8), math.inf)
DERIVATIVE_LOWER_BOUND = math.nextafter(
    1.0 - math.nextafter(0.8 * Q_DERIVATIVE_MINIMUM, math.inf), -math.inf)
CERTIFICATE_RESIDUAL_LIMIT = 0.001
CERTIFICATE_MAX_LEAVES = 250_000
SQRT5_INTERVAL = (math.nextafter(math.sqrt(5.0), -math.inf),
                  math.nextafter(math.sqrt(5.0), math.inf))


def exact_rho(b, p):
    """Solve Q in rho-1 so endpoints retain their exact limiting values."""
    b, p = np.broadcast_arrays(np.asarray(b, float), np.asarray(p, float))
    complement = 1.0 - p
    denominator = p * p + complement * complement
    q = p * p / denominator
    q5 = q**5
    c3 = b * math.sqrt(5.0) * p**5 * complement / denominator**3
    c1 = 1.0 - q
    at_one = q5 + c3 - q
    low = np.full_like(q, -0.5)
    high = np.full_like(q, 1.0)
    for _ in range(70):
        delta = (low + high) * 0.5
        fifth = delta * (5.0 + delta * (10.0 + delta * (10.0 + delta * (5.0 + delta))))
        third = delta * (3.0 + delta * (3.0 + delta))
        residual = at_one + q5 * fifth + c3 * third + c1 * delta
        below = residual < 0.0
        low = np.where(below, delta, low)
        high = np.where(below, high, delta)
    return 1.0 + (low + high) * 0.5


def chebyshev_to_power(coefficients):
    shape = coefficients.shape
    first = np.zeros_like(coefficients)
    for j in range(shape[1]):
        values = np.polynomial.chebyshev.cheb2poly(coefficients[:, j])
        first[:len(values), j] = values
    result = np.zeros_like(coefficients)
    for i in range(shape[0]):
        values = np.polynomial.chebyshev.cheb2poly(first[i, :])
        result[i, :len(values)] = values
    return result


def fit_rational_candidate(degree_b, degree_p, denominator_b, denominator_p):
    count = 64
    nodes = np.cos(np.pi * (np.arange(count) + 0.5) / count)
    x, y = np.meshgrid(nodes, nodes, indexing="ij")
    b, p = (x + 1.0) / 3.0, (y + 1.0) * 0.5
    target = ((exact_rho(b, p) - 1.0) / (p * (1.0 - p))).ravel()
    numerator_x = np.polynomial.chebyshev.chebvander(x.ravel(), degree_b)
    numerator_y = np.polynomial.chebyshev.chebvander(y.ravel(), degree_p)
    numerator_basis = (numerator_x[:, :, None] * numerator_y[:, None, :]).reshape(
        x.size, (degree_b + 1) * (degree_p + 1))
    denominator_x = np.polynomial.chebyshev.chebvander(x.ravel(), denominator_b)
    denominator_y = np.polynomial.chebyshev.chebvander(y.ravel(), denominator_p)
    denominator_tensor = (denominator_x[:, :, None] * denominator_y[:, None, :]).reshape(
        x.size, (denominator_b + 1) * (denominator_p + 1))
    denominator_basis = np.delete(denominator_tensor, 0, axis=1)
    design = np.concatenate((numerator_basis, -target[:, None] * denominator_basis), axis=1)
    weights = np.ones_like(target)
    for _ in range(5):
        solution, _, _, _ = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)
        denominator_chebyshev = np.insert(solution[numerator_basis.shape[1]:], 0, 1.0)
        denominator_values = 1.0 + denominator_basis @ denominator_chebyshev[1:]
        weights = 1.0 / np.maximum(np.abs(denominator_values), 0.05)
    numerator_chebyshev = solution[:numerator_basis.shape[1]].reshape(degree_b + 1, degree_p + 1)
    denominator_chebyshev = denominator_chebyshev.reshape(denominator_b + 1, denominator_p + 1)
    return {
        "degree_b": degree_b,
        "degree_p": degree_p,
        "degree_denominator_b": denominator_b,
        "degree_denominator_p": denominator_p,
        "operation_estimate": (degree_b + 1) * degree_p + degree_b
                                + (denominator_b + 1) * denominator_p + denominator_b + 6,
        "numerator": chebyshev_to_power(numerator_chebyshev).tolist(),
        "denominator": chebyshev_to_power(denominator_chebyshev).tolist(),
    }


def evaluate_polynomial(coefficients, x, y):
    result = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
    for row in reversed(coefficients):
        row_value = np.zeros_like(result)
        for coefficient in reversed(row):
            row_value = row_value * y + coefficient
        result = result * x + row_value
    return result


def candidate_rho(candidate, b, p):
    x, y = 3.0 * b - 1.0, 2.0 * p - 1.0
    numerator = evaluate_polynomial(candidate["numerator"], x, y)
    denominator = evaluate_polynomial(candidate["denominator"], x, y)
    return 1.0 + p * (1.0 - p) * numerator / denominator


def candidate_rho_float32(candidate, b, p):
    b, p = np.asarray(b, np.float32), np.asarray(p, np.float32)
    x = np.float32(3.0) * b - np.float32(1.0)
    y = np.float32(2.0) * p - np.float32(1.0)
    numerator = np.zeros(np.broadcast_shapes(b.shape, p.shape), dtype=np.float32)
    for row in reversed(candidate["numerator"]):
        row_value = np.zeros_like(numerator)
        for coefficient in reversed(row):
            row_value = row_value * y + np.float32(coefficient)
        numerator = numerator * x + row_value
    denominator = np.zeros_like(numerator)
    for row in reversed(candidate["denominator"]):
        row_value = np.zeros_like(numerator)
        for coefficient in reversed(row):
            row_value = row_value * y + np.float32(coefficient)
        denominator = denominator * x + row_value
    return np.float32(1.0) + p * (np.float32(1.0) - p) * numerator / denominator


def residual(b, p, rho):
    complement = 1.0 - p
    denominator = p * p + complement * complement
    q = p * p / denominator
    c3 = b * math.sqrt(5.0) * p**5 * complement / denominator**3
    return q**5 * rho**5 + c3 * rho**3 + (1.0 - q) * rho - 1.0


def down(value):
    return math.nextafter(value, -math.inf)


def up(value):
    return math.nextafter(value, math.inf)


def add(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def sub(a, b):
    return add(a, (-b[1], -b[0]))


def mul(a, b):
    values = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return down(min(values)), up(max(values))


def power(value, exponent):
    low, high = value
    if exponent % 2 == 0:
        low_base = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
        value = (low_base, max(abs(low), abs(high)))
    result = (1.0, 1.0)
    for _ in range(exponent):
        result = mul(result, value)
    return result


def divide_positive(a, b):
    if b[0] <= 0.0:
        return -math.inf, math.inf
    return mul(a, (down(1.0 / b[1]), up(1.0 / b[0])))


def polynomial_interval(coefficients, value):
    result = (0.0, 0.0)
    for coefficient in reversed(coefficients):
        interval = coefficient if isinstance(coefficient, tuple) else (coefficient, coefficient)
        result = add(mul(result, value), interval)
    return result


def candidate_interval(candidate, b, p):
    x = sub(mul((3.0, 3.0), b), (1.0, 1.0))
    y = sub(mul((2.0, 2.0), p), (1.0, 1.0))
    numerator = (0.0, 0.0)
    for row in reversed(candidate["numerator"]):
        numerator = add(mul(numerator, x), polynomial_interval(row, y))
    denominator = numerator_interval(candidate["denominator"], x, y)
    quotient = divide_positive(numerator, denominator)
    scale = mul(p, sub((1.0, 1.0), p))
    return add((1.0, 1.0), mul(scale, quotient)), denominator


def numerator_interval(coefficients, x, y):
    result = (0.0, 0.0)
    for row in reversed(coefficients):
        result = add(mul(result, x), polynomial_interval(row, y))
    return result


def candidate_gradient_interval(candidate, b, p):
    x = sub(mul((3.0, 3.0), b), (1.0, 1.0))
    y = sub(mul((2.0, 2.0), p), (1.0, 1.0))
    coefficients = candidate["numerator"]
    derivative_x = [[mul((index, index), (value, value)) for value in row]
                    for index, row in enumerate(coefficients) if index]
    derivative_y = [[mul((index, index), (value, value))
                     for index, value in enumerate(row) if index]
                    for row in coefficients]
    numerator = numerator_interval(coefficients, x, y)
    p_b = mul((3.0, 3.0), numerator_interval(derivative_x, x, y))
    numerator_p = mul((2.0, 2.0), numerator_interval(derivative_y, x, y))
    denominator = numerator_interval(candidate["denominator"], x, y)
    denominator_coefficients = candidate["denominator"]
    denominator_x = [[mul((index, index), (value, value)) for value in row]
                     for index, row in enumerate(denominator_coefficients) if index]
    denominator_y = [[mul((index, index), (value, value))
                      for index, value in enumerate(row) if index]
                     for row in denominator_coefficients]
    d_b = mul((3.0, 3.0), numerator_interval(denominator_x, x, y))
    denominator_p = mul((2.0, 2.0), numerator_interval(denominator_y, x, y))
    complement = sub((1.0, 1.0), p)
    scale = mul(p, complement)
    quotient = divide_positive(numerator, denominator)
    rho = add((1.0, 1.0), mul(scale, quotient))
    quotient_b = divide_positive(sub(mul(p_b, denominator), mul(numerator, d_b)), power(denominator, 2))
    rho_b = mul(scale, quotient_b)
    quotient_p = divide_positive(sub(mul(numerator_p, denominator), mul(numerator, denominator_p)), power(denominator, 2))
    rho_p = add(mul(sub((1.0, 1.0), mul((2.0, 2.0), p)), quotient), mul(scale, quotient_p))
    return rho, denominator, rho_b, rho_p


def residual_interval(b, p, rho):
    complement = sub((1.0, 1.0), p)
    denominator = add(power(p, 2), power(complement, 2))
    q = divide_positive(power(p, 2), denominator)
    c3 = divide_positive(mul(mul(mul(b, SQRT5_INTERVAL), power(p, 5)), complement), power(denominator, 3))
    fifth = mul(power(q, 5), power(rho, 5))
    third = mul(c3, power(rho, 3))
    linear = mul(sub((1.0, 1.0), q), rho)
    return sub(add(add(fifth, third), linear), (1.0, 1.0))


def mean_value_residual_interval(candidate, b, p, rho, rho_b, rho_p):
    complement_p = sub((1.0, 1.0), p)
    denominator = add(power(p, 2), power(complement_p, 2))
    q = divide_positive(power(p, 2), denominator)
    q_derivative = divide_positive(mul((2.0, 2.0), mul(p, complement_p)), power(denominator, 2))
    denominator_derivative = sub(mul((4.0, 4.0), p), (2.0, 2.0))
    c3_b = divide_positive(mul(SQRT5_INTERVAL, mul(power(p, 5), complement_p)), power(denominator, 3))
    c3 = mul(b, c3_b)
    c3_derivative_factor = sub(mul(sub((5.0, 5.0), mul((6.0, 6.0), p)), denominator),
                               mul((3.0, 3.0), mul(mul(p, complement_p), denominator_derivative)))
    c3_p = divide_positive(mul(mul(mul(b, SQRT5_INTERVAL), power(p, 4)), c3_derivative_factor), power(denominator, 4))
    complement = sub((1.0, 1.0), q)
    q4, q5 = power(q, 4), power(q, 5)
    rho2, rho3, rho4, rho5 = power(rho, 2), power(rho, 3), power(rho, 4), power(rho, 5)
    derivative_rho = add(add(mul((5.0, 5.0), mul(q5, rho4)),
                             mul((3.0, 3.0), mul(c3, rho2))),
                         complement)
    derivative_b = add(mul(c3_b, rho3), mul(derivative_rho, rho_b))
    derivative_p = add(sub(add(mul((5.0, 5.0), mul(mul(q4, q_derivative), rho5)),
                                 mul(c3_p, rho3)), mul(q_derivative, rho)),
                       mul(derivative_rho, rho_p))
    center_b, center_p = sum(b) * 0.5, sum(p) * 0.5
    center_rho, _ = candidate_interval(candidate, (center_b, center_b), (center_p, center_p))
    center_residual = residual_interval((center_b, center_b), (center_p, center_p), center_rho)
    b_offset = sub(b, (center_b, center_b))
    p_offset = sub(p, (center_p, center_p))
    return add(center_residual, add(mul(derivative_b, b_offset), mul(derivative_p, p_offset)))


def certify(candidate):
    heap = []
    serial, residual_witness, leaves = 0, 0.0, 0

    def add_box(box):
        nonlocal serial, residual_witness, leaves
        b, p = box
        rho, denominator, rho_b, rho_p = candidate_gradient_interval(candidate, b, p)
        center_b, center_p = sum(b) * 0.5, sum(p) * 0.5
        center_rho = float(candidate_rho(candidate, center_b, center_p))
        if not 0.5 <= center_rho <= 2.0:
            raise ValueError("candidate leaves certified root interval")
        residual_witness = max(residual_witness,
                               abs(float(residual(center_b, center_p, center_rho))))
        proven = denominator[0] > 0.0 and rho[0] >= 0.5 and rho[1] <= 2.0
        bound = mean_value_residual_interval(
            candidate, b, p, rho, rho_b, rho_p) if proven else (-math.inf, math.inf)
        upper = max(abs(bound[0]), abs(bound[1]))
        heapq.heappush(heap, (-upper, serial, box))
        serial += 1
        leaves += 1

    add_box(((0.0, up(2.0 / 3.0)), (0.0, 0.5)))
    add_box(((0.0, up(2.0 / 3.0)), (0.5, 1.0)))
    while heap and leaves < CERTIFICATE_MAX_LEAVES:
        largest_upper = -heap[0][0]
        if math.isfinite(largest_upper) and largest_upper <= CERTIFICATE_RESIDUAL_LIMIT:
            return {
                "certified": True,
                "rho_range": [0.5, 2.0],
                "denominator_strictly_positive": True,
                "residual_witness": residual_witness,
                "residual_upper_bound": largest_upper,
                "rho_error_upper_bound": largest_upper / DERIVATIVE_LOWER_BOUND,
                "leaf_boxes": leaves,
                "derivative_lower_bound": DERIVATIVE_LOWER_BOUND,
                "derivative_bound_argument": (
                    "Q'(rho)>=1-q+5*q^5/16. Its minimum is "
                    "1-4/5*(16/25)^(1/4), bounded below by the reported value."),
            }
        _, _, (b, p) = heapq.heappop(heap)
        leaves -= 1
        if (b[1] - b[0]) * 1.5 >= p[1] - p[0]:
            middle = sum(b) * 0.5
            children = (((b[0], middle), p), ((middle, b[1]), p))
        else:
            middle = sum(p) * 0.5
            children = ((b, (p[0], middle)), (b, (middle, p[1])))
        for child in children:
            add_box(child)
    return {
        "certified": False,
        "reason": "interval subdivision limit reached",
        "leaf_boxes": leaves,
        "residual_witness": residual_witness,
        "largest_remaining_upper_bound": -heap[0][0],
    }


def production_certificate(numerator, denominator):
    """Certify the exact arrays used by the production graph emitter."""
    candidate = {
        "degree_b": len(numerator) - 1,
        "degree_p": len(numerator[0]) - 1,
        "degree_denominator_b": len(denominator) - 1,
        "degree_denominator_p": len(denominator[0]) - 1,
        "operation_estimate": 0,
        "numerator": [list(row) for row in numerator],
        "denominator": [list(row) for row in denominator],
    }
    return certify(candidate)


def measure(candidate, b, p, expected):
    actual = candidate_rho(candidate, b, p)
    actual32 = candidate_rho_float32(candidate, b, p)
    error = np.abs(actual - expected)
    error32 = np.abs(actual32 - expected)
    index = np.unravel_index(np.argmax(error32), error32.shape)
    denominator = evaluate_polynomial(candidate["denominator"], 3.0 * b - 1.0, 2.0 * p - 1.0)
    return {
        "maximum_absolute_rho_error": float(error.max()),
        "maximum_absolute_rho_error_float32": float(error32.max()),
        "denominator_grid_minimum": float(denominator.min()),
        "candidate_grid_range": [float(actual32.min()), float(actual32.max())],
        "maximum_error_witness_float32": {
            "b": float(b[index]), "p": float(p[index]),
            "rho_exact": float(expected[index]), "rho_candidate": float(actual32[index]),
        },
    }


def write_outputs(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    b, p = np.meshgrid(np.linspace(0.0, 2.0 / 3.0, 401), np.linspace(0.0, 1.0, 401), indexing="ij")
    expected = exact_rho(b, p)
    candidate = fit_rational_candidate(3, 6, 2, 4)
    candidate["measurements"] = measure(candidate, b, p, expected)
    candidate["closed_domain_certificate"] = certify(candidate)
    payload = {
        "formula": "rho=1+p*(1-p)*P(3*b-1,2*p-1)/D(3*b-1,2*p-1)",
        "coefficients": "ascending centered power basis, numerator row i is coefficient of x^i",
        "p": "R^2/(R^2+sqrt(5)*A^2)",
        "q": "p^2/(p^2+(1-p)^2) = R^4/(R^4+5*A^4)",
        "equation": "q^5*rho^5 + b*q^2*sqrt(5*q*(1-q))*rho^3 + (1-q)*rho - 1 = 0",
        "domain": {"b": [0.0, 2.0 / 3.0], "p": [0.0, 1.0]},
        "candidate_degrees": [candidate["degree_b"], candidate["degree_p"],
                              candidate["degree_denominator_b"], candidate["degree_denominator_p"]],
        "candidate": candidate,
    }
    for filename in ("coefficients.json", "report.json"):
        (output_dir / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Adaptance Inverse Fit", "", "The candidate retains rho=1 at p=0 and p=1.", "",
             "| Numerator b/p, denominator b/p | Estimated operations | Max grid rho error | Max float32 rho error | Certificate |",
             "|---|---:|---:|---:|---|"]
    m = candidate["measurements"]
    certificate = candidate["closed_domain_certificate"]
    status = (f"rho in [0.5, 2], residual <= {certificate['residual_upper_bound']:.8g}, "
              f"rho error <= {certificate['rho_error_upper_bound']:.8g}") if certificate.get("certified") else certificate.get("reason", "failed")
    lines.append(f"| {candidate['degree_b']}/{candidate['degree_p']}/"
                 f"{candidate.get('degree_denominator_b', 0)}/{candidate['degree_denominator_p']} | "
                 f"{candidate['operation_estimate']} | {m['maximum_absolute_rho_error']:.9g} | "
                 f"{m['maximum_absolute_rho_error_float32']:.9g} | {status} |")
    lines.extend(["", "Closed-domain certificate for the production candidate.", "",
                  "```json", json.dumps(candidate["closed_domain_certificate"], indent=2), "```", "",
                  "The interval certificate bounds the exact real rational expression. "
                  "The dense float32 measurements are empirical. HDR-code admission is assessed separately."])
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(args.output_dir)


if __name__ == "__main__":
    main()
