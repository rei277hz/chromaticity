"""Finite output publication for the production Compositor Grade topology."""

from .graph import FLOAT_MAX


def finite_color(graph, color, *, observed=(), valid=1.):
    """Reject observed nonfinite values without mixing NaNs into magenta.

    Limit the unused operand to zero on invalid pixels. This keeps infinity
    out of the mix even if the compositor materializes it in half precision.
    Valid HDR values retain the host's full representable range.
    """
    components = graph.split(color)
    for value in (*observed, *components):
        valid = graph.mul(valid, graph.lt(graph.abs(value), FLOAT_MAX))
    high = graph.mul(valid, FLOAT_MAX)
    low = graph.sub(0., high)
    # Put finite operands first so the invalid branch also removes NaNs.
    clean = graph.vector(tuple(
        graph.maximum(low, graph.minimum(high, value)) for value in components
    ))
    return graph.vselect(valid, clean, (1., 0., 1.)), valid


__all__ = ("finite_color",)
