"""Landmark study diagnostics on replayed settings, including frozen transition sweeps."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_density as density, control_landmarks as model, control_landmark_select as select
from . import control_toning as parent, control_toning_replay as replay, control_toning_select as previous
from . import optimizer, stages


INPUTS = (9, 10, 11, model.FIT, model.SHADOW, model.TRANSITION, *range(model.RISES.start, model.RISES.stop),
          *model.COLOR.ravel())
REFERENCES = {**replay.REFERENCE_MOVES, "sources": (9, 10, 11), "shadow": (model.SHADOW,),
              "slope": (density.SHOULDER.stop - 1,)}
TRANSITIONS = np.array([1., 3.75, 7.5, 15., 30., 60., 120., 240., 480., 960., model.UPPER_J])


def basis(height, design):
    knots = design.knots[1]
    t = np.clip((np.asarray(height)[..., None] - knots[:-1]) / np.diff(knots), 0., 1.)
    return t - np.concatenate((t[..., 1:], np.zeros_like(t[..., :1])), axis=-1)


@jax.jit
def _jacobian(samples, values, knots):
    def move(p):
        ab = stages._adapt(jnp.abs(p[0]), p[1:], values, anchors=knots)
        return jnp.concatenate((p[:1], ab))

    return jax.vmap(jax.jacfwd(move))(samples)


def screen(theta, design):
    knots = design.knots[1]
    values = theta[design.colors]
    sides = knots[:, None] + np.array([-1.e-7, 1.e-7])
    samples = np.vstack([previous.SIGNED_GRID, np.column_stack((sides.ravel(), np.zeros((sides.size, 2))))])
    det = np.linalg.det(np.asarray(_jacobian(samples, values, knots)))
    both = stages._adapt(jnp.abs(sides), np.zeros((*sides.shape, 2)), values, anchors=knots)
    jump = float(np.max(np.abs(np.diff(both, axis=1))))
    if not np.isfinite(det).all() or not np.isfinite(jump):
        raise FloatingPointError("Invalid Toning Jacobian or join")
    return {"tested": len(det), "nonfinite": 0, "nonpositive": int((det <= 0.).sum()),
            "minimum": float(det.min()), "max_join_jump": jump,
            "passed": bool(np.all(det > 0.) and jump < 1.e-3)}


_incoming = jax.jit(model.incoming, static_argnames="design")
_finish = jax.jit(parent.finish, static_argnames="mode")


def transition_sweep(theta, colored, mode, residual, weights, halves, *, grid=TRANSITIONS):
    """Move only the transition, explicitly distinguishing sensitivity from a refit."""
    fitted = theta[model.TRANSITION]
    positions = np.unique(np.r_[grid, np.clip(fitted * np.exp2(np.arange(-1., 1.1, .5)), grid[0], grid[-1])])
    _, reference = _finish(theta, colored, mode, shadow=fitted)
    records = []
    for position in positions:
        _, shifted = _finish(theta, colored, mode, shadow=position)
        errors = residual + np.asarray(shifted - reference)
        if not np.isfinite(errors).all():
            raise FloatingPointError("Nonfinite transition sweep")
        records.append({"j": float(position), **{
            part: optimizer.replay_loss(errors[mask], weights[mask]) for part, mask in halves.items()
        }})
    return records


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    supported = halves["holdout"] & (weights > 0.)
    points = _incoming(theta, scene, design=design)
    z = np.abs(np.asarray(points[:, 0]))
    colored = model.tint(points, theta, design)
    references = dict(REFERENCES, sources=(*design.sources, 11))
    return dict(curves=replay.curves(theta, design, mapping=model.curve, basis=basis,
                                     sources=design.sources, colors=design.colors),
                screen=screen(theta, design),
                transition=transition_sweep(theta, colored, mode, residual, weights, halves),
                mapped=replay.band_errors(z, basis(z, design), residual, weights, halves),
                overlap=replay.overlap(theta, design, scene[supported], mode, weights[supported],
                                       render=model.render, references=references, inputs=INPUTS))


if __name__ == "__main__":
    replay.main(model=model, measure=diagnostics, phases=select.PHASES, read_batches=select.batches)
