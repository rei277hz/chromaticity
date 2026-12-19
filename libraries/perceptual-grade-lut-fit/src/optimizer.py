"""Independent replay statistics and inputs for the Kodak research tools."""
import numpy as np

from . import cube, linear, metric


def inputs(path):
    codes, target = cube.load_cube(path)
    return linear.cineon_to_ap1(codes), metric.reference_ucs(target**2.4)


def replay_loss(residual, weights):
    return float(np.average(np.sum(residual**2, axis=-1), weights=weights))


def statistics(residual, weights=None):
    delta_e = np.linalg.norm(residual, axis=-1)
    if weights is None:
        p95 = np.percentile(delta_e, 95)
        worst = np.argmax(delta_e)
    else:
        supported = np.flatnonzero(weights > 0)
        order = supported[np.argsort(delta_e[supported])]
        cumulative = np.cumsum(weights[order])
        p95 = delta_e[order[np.searchsorted(cumulative, .95 * cumulative[-1])]]
        worst = supported[np.argmax(delta_e[supported])]
    return {
        "loss": replay_loss(residual, weights),
        "mean_delta_e": float(np.average(delta_e, weights=weights)),
        "p95_delta_e": float(p95),
        "max_delta_e": float(delta_e[worst]),
        "worst_vertex": int(worst),
    }
