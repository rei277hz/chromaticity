"""Check display-bound AP1 values and plot isolated C/M/Y deficit sweeps."""
from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_output as model, ap1_guard, chart


def _probes():
    values = (-100., -2., -1., -.01, 0., .01, .5, 1., 2., 100.)
    return np.asarray(list(product(values, repeat=3)))


@partial(jax.jit, static_argnums=0)
def _output(options, theta, points):
    rgb = ap1_guard.decode(chart.close(points))
    rows = jnp.vstack((rgb, _probes()))
    mapped = model.compress(options, theta, rows)

    def sample_loss(settings, x):
        return model.compress(options, settings, x).sum()

    gradients = jax.grad(sample_loss, argnums=(0, 1))(theta, rows)
    finite = jnp.isfinite(gradients[0]).all() & jnp.isfinite(gradients[1]).all()
    return rows, mapped, finite


def screen(options, theta, points):
    rows, mapped, gradients = map(np.asarray, _output(options, theta, points))
    hard = np.maximum(rows, 0.)
    peak = hard.max(axis=1)
    neutral = np.ptp(rows, axis=1) == 0.
    err = np.maximum.reduce([
        np.max(hard - mapped, axis=1),
        np.abs(mapped.max(axis=1) - peak),
        np.where(neutral, np.max(np.abs(hard - mapped), axis=1), 0.),
    ]) / (1. + peak)
    threshold, limit, power = model.parameters(options, theta)
    finite = np.isfinite(err)
    failed = (~finite) | (err > 1.e-10) | (mapped.min(axis=1) < 0.)
    return {"passed": bool(not np.any(failed) and gradients), "tested": len(rows),
            "max_error": float(err.max()) if finite.all() else None, "gradient_finite": bool(gradients),
            "failures": int(failed.sum()), "softened": int(np.any(mapped[:len(points)] > hard[:len(points)], axis=1).sum()),
            "thresholds": threshold.tolist(), "limits": limit.tolist(),
            "roll_off": None if "shoulder-poly" in options else float(power)}


def curves(options, theta):
    x = np.linspace(-1., 1., 201)
    series = {}
    for i, name in enumerate(("Cyan", "Magenta", "Yellow")):
        samples = np.ones((len(x), 3))
        samples[:, i] = x
        y = model.compress(options, theta, jnp.asarray(samples))
        series[f"{name} channel"] = [x.tolist(), y[:, i].tolist()]
    return series
