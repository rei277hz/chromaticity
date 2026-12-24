"""Replay the rounded designs and screen the shoulder on every winning chart."""
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_density as density, control_protection_replay as previous, control_protection_select as select
from . import control_slope as study, control_toning as parent, control_toning_replay as replay, stages


TOLERANCE = 1.e-8


def stress(a, knee):
    """Probe both sides of the transition and knee on both signed branches."""
    h = np.array([1.e-5, .01, .1, .5, 1. - 1.e-8, 1., 1. + 1.e-8, 1.5, 3.]) * a
    levels = np.r_[-h, 0., h]
    radii = np.broadcast_to([0., .001, 1., 20., 100., 400.], (len(levels), 6))
    boundary = np.abs(levels[:, None]) * stages.chroma_slope.raw_saturation(knee)
    c = np.column_stack((radii, boundary * [1. - 1.e-8, 1., 1. + 1.e-8])).ravel()
    return np.column_stack((np.repeat(levels, 9), -.6 * c, .8 * c))


@partial(jax.jit, static_argnames="shape")
def round_trip(points, controls, a, shape):
    mapped = stages._shoulder(points[:, 0], points[:, 1:], controls, shadow=a, shape=shape)
    back = stages._shoulder(mapped[:, 0], mapped[:, 1:], controls, shadow=a, shape=shape, inverse=True)
    return jnp.max(jnp.abs(back - points) / (1. + jnp.abs(points)), axis=1)


def screen(points, controls, design):
    probes = stress(design.transition, controls[1])
    rows = jnp.vstack((points, probes))
    errors = np.asarray(round_trip(rows, controls, design.transition, design.slope_shape))
    finite = np.isfinite(errors)
    failures = int(np.count_nonzero(~finite | (errors > TOLERANCE)))
    return {"chart": len(points), "synthetic": len(probes), "tolerance": TOLERANCE,
            "max_error": float(errors[finite].max()) if finite.any() else None,
            "nonfinite": int((~finite).sum()), "failures": failures, "passed": failures == 0}


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    result, colored = previous.measure(theta, design, scene, mode, residual, weights, halves)
    ja, ab = parent.before_shoulder(theta, colored)
    result["inverse_screen"] = screen(jnp.column_stack((ja, ab)), theta[density.SHOULDER], design)
    return result


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=select.PHASES, read_batches=select.batches)
