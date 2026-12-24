"""Measure the two responses on the actual fitted charts and on signed probes."""
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance as study, control_appearance_select as select
from . import control_landmark_replay as landmarks, control_landmarks as model
from . import control_protection_replay as protection, control_slope_replay as slope
from . import control_three_replay as three, control_toning_replay as replay


REFERENCES = {"appearance": study.APPEARANCE_INDICES, "follow": study.FOLLOW_INDICES}
HEIGHTS = (-65., 0., 5., 20., 65., 100., 200.)
RADII = np.linspace(0., 160., 161)
STOPS = np.linspace(-4., 4., 161)


def responses(theta, design):
    """Sample the actual forward equations, including the slope-dependent change in J_A."""
    j, c = np.meshgrid(HEIGHTS, RADII, indexing="ij")
    points = jnp.asarray(np.stack((j, c, np.zeros_like(c)), axis=-1))
    radial = study.radial(points, theta, design)
    final = study.appearance(points, theta, design)
    gain = study.follow_gain(np.exp2(STOPS), theta, design.follow)
    return {
        "radial": radial[..., 1].tolist(), "compressed": final[..., 1].tolist(),
        "shift": (final[..., 0] - j).tolist(), "follow_gain": gain.tolist(),
        "strength": float(np.sqrt(theta[study.STRENGTH]) if design.compression == "algebraic"
                          else theta[study.STRENGTH]),
    }


def _error(points, recovered):
    return jnp.max(jnp.abs(recovered - points) / (1. + jnp.abs(points)), axis=-1)


@partial(jax.jit, static_argnames="design")
def _inspect(theta, scene, probes, design, angles=None):
    # Follow preserves H–K brightness. Hold the measured local Tone contrast
    # fixed during its inverse, including on either side of the split.
    opened = study.original.enter(theta, scene)
    toned, e = study.map_tone(theta, study.parent.warp_opened(theta, opened, angles=angles))
    rows = jnp.vstack((toned, probes))
    contrast = jnp.r_[e, jnp.exp2(jnp.linspace(-8., 8., len(probes)))]
    moved = study.follow(rows, contrast, theta, design.follow)
    restored = study.follow(moved, contrast, theta, design.follow, inverse=True)
    incoming = study.after_tone(theta, toned, e, design)
    tinted = model.tint(incoming, theta, study.FIXED.landmarks)
    colors = jnp.vstack((tinted, probes))
    shaped = study.appearance(colors, theta, design)
    back = study.appearance(shaped, theta, design, inverse=True)
    return jnp.abs(incoming[:, 0]), _error(rows, restored), _error(colors, back)


def screen(errors, size):
    finite = np.isfinite(errors)
    failed = ~finite | (errors > slope.TOLERANCE)
    return {"max_error": float(errors[finite].max()) if finite.any() else None,
            "nonfinite": int((~finite).sum()), "failures": int(failed.sum()),
            "chart_failures": int(failed[:size].sum()), "synthetic_failures": int(failed[size:].sum())}


def measure(theta, design, scene, residual, weights, halves, *, angles=None, widths=60.):
    fixed = study.FIXED
    d = fixed.landmarks
    curves = replay.curves(theta, d, mapping=model.curve, basis=landmarks.basis, sources=d.sources, colors=d.colors)
    three.spacing(curves["landmarks"], design.key)
    probes = slope.stress(fixed.transition, theta[study.KNEE])
    z, follow, appearance = map(np.asarray, _inspect(theta, scene, probes, design, angles))
    inverse = {"chart": len(scene), "synthetic": len(probes), "tolerance": slope.TOLERANCE,
               "appearance": screen(appearance, len(scene)), "follow": screen(follow, len(scene))}
    inverse["passed"] = not any(inverse[k]["failures"] for k in REFERENCES)
    return dict(curves=curves, screen=landmarks.screen(theta, d),
                warp_screen=protection.screen(theta, fixed, widths=widths), inverse_screen=inverse,
                mapped=replay.band_errors(z, landmarks.basis(z, d), residual, weights, halves))


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    result = measure(theta, design, scene, residual, weights, halves)
    supported = halves["holdout"] & (weights > 0.)
    overlap = replay.overlap(theta, design, scene[supported], mode, weights[supported],
                             render=study.render, references=REFERENCES,
                             inputs=(*study.APPEARANCE_INDICES, *study.FOLLOW_INDICES))
    return dict(result, responses=responses(theta, design), overlap=overlap)


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=select.PHASES, read_batches=select.batches)
