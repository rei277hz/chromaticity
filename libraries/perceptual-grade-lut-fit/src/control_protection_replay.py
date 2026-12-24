"""Validate and replay the 32-start fits, including the actual Warp response."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_landmark_replay as previous, control_landmarks as model, control_protection as study
from . import control_protection_select as select, control_three_replay as three, control_toning_replay as replay, full


_incoming = jax.jit(study.incoming, static_argnames="design")


def screen(theta, design, *, widths=60.):
    """Check the winner's certified angle map and monotonic Exposure protection."""
    controls = theta[full.WARP]
    x = np.r_[0., np.geomspace(1.e-6, 1.e6, 513)]
    half_index = int(np.argmin(np.abs(x - 1.)))
    chart = np.column_stack((np.ones(len(x)), x * controls[-1], np.zeros(len(x))))
    charts = jnp.asarray(np.vstack([chart, -chart, [0., 0., 0.], [0., -1., 2.]]))
    values = np.asarray(study.weight(charts, controls[-1], design.curve, theta[study.EXPONENT]))
    w, opposite = np.split(values[:-2], 2)
    passed = bool(study.PARENT.certified(controls, widths=widths) and np.isfinite(values).all()
                  and (np.diff(w) >= -1.e-12).all() and np.array_equal(w, opposite)
                  and np.array_equal(values[-2:], [0., 1.]) and w[0] == 0.
                  and abs(w[half_index] - .5) < 1.e-12 and (w >= 0.).all() and (w <= 1.).all())
    return {"passed": passed, "tested": len(values), "half_weight": float(w[half_index])}


def measure(theta, design, scene, mode, residual, weights, halves):
    d = design.landmarks
    curves = replay.curves(theta, d, mapping=model.curve, basis=previous.basis, sources=d.sources, colors=d.colors)
    three.spacing(curves["landmarks"], design.key)
    points = _incoming(theta, scene, design=design)
    z = np.abs(np.asarray(points[:, 0]))
    colored = model.tint(points, theta, d)
    supported = halves["holdout"] & (weights > 0.)
    inputs = (*previous.INPUTS, full.WARP.stop - 1)
    overlap = replay.overlap(theta, design, scene[supported], mode, weights[supported],
                             render=study.render, references=previous.REFERENCES, inputs=inputs)
    result = dict(curves=curves, screen=previous.screen(theta, d), warp_screen=screen(theta, design),
                  overlap=overlap, mapped=replay.band_errors(z, previous.basis(z, d), residual, weights, halves))
    return result, colored


def diagnostics(theta, design, scene, mode, residual, weights, halves, *, grid=select.SWEEP):
    result, colored = measure(theta, design, scene, mode, residual, weights, halves)
    result["transition"] = previous.transition_sweep(theta, colored, mode, residual, weights, halves, grid=grid)
    return result


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=select.PHASES, read_batches=select.batches)
