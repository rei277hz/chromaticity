"""Native Adaptance inverse using the shared fitted 2D correction table."""

from ..kernel.adaptance_lookup import DENOMINATOR, NUMERATOR


def _polynomial(graph, coefficients, x, y):
    value = 0.
    for row in reversed(coefficients):
        horizontal = row[-1]
        for coefficient in reversed(row[:-1]):
            horizontal = graph.madd(horizontal, y, coefficient)
        value = graph.madd(value, x, horizontal)
    return value


def rho(graph, b, p):
    """Keep the original rational fit for offline comparison and probes."""
    x = graph.clamp(graph.madd(3., b, -1.), -1., 1.)
    y = graph.clamp(graph.madd(2., p, -1.), -1., 1.)
    numerator = _polynomial(graph, NUMERATOR, x, y)
    denominator = _polynomial(graph, DENOMINATOR, x, y)
    correction = graph.mul(p, graph.sub(1., p))
    return graph.madd(correction, graph.div(numerator, denominator), 1.)
