"""Original integrated Tone paired with the same one-pass Toning models and fit budgets."""
import argparse
from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp

from . import alt_model, alt_order_knots as laws, alt_order_run as run, alt_output, alt_tone
from . import balance_model as exact, chart, control_appearance, control_density, control_landmarks
from . import control_model, control_toning, stages, warp_fit, warp_pipeline, xyz

PARENT = exact.PARENT
physical = exact.physical
decode = exact.decode


@dataclass(frozen=True)
class Design(exact.Design):
    """Reuse the matched Warp starts and controls, restoring the native Remap Fit coordinate."""
    @property
    def key(self):
        return "integrated-" + super().key

    @cached_property
    def controls(self):
        return alt_model.Design.make({s: opts for s, opts in super().controls.edits if s != "tone"})

    def mask(self, mode):
        active = super().mask(mode)
        if "drop-tangent" in self.edits:
            active[alt_tone.FIT] = False
        return active

    def fields(self):
        return dict(super().fields(), tone_family="integrated")


ORDERS = tuple(Design(d.prefix, d.appearance, d.hue) for d in exact.ORDERS)


def original(theta, points, target, follow):
    def curve(x):
        return control_landmarks.curve(x, theta, warp_pipeline._BASE, target)
    toned, elasticity = control_toning.map_brightness(points, curve)
    return control_appearance.follow(toned, elasticity, theta, "stronger") if follow else toned


def advance(token, theta, points, knots, design, choice=None, *, inverse=False, lookup=None):
    if token != "T":
        return exact.advance(token, theta, points, knots, design, inverse=inverse)
    with jax.named_scope("pg_T"):
        follow = "drop-follow" not in design.edits
        if lookup is not None:
            return lookup(theta, points, knots[0], inverse=inverse, follow=follow)
        if inverse:
            raise ValueError("Integrated Tone inversion requires a prepared table")
        return original(theta, points, knots[0], follow)


def grade(theta, scene, *, design, display=False, inverse=False, knots=None, lookup=None):
    if display and inverse:
        raise ValueError("The display limiter has no unique inverse")
    if knots is None:
        knots = laws.knots(design.locations)
    with jax.named_scope("pg_BlackSettings"):
        if "drop-black" not in design.edits:
            theta = laws.settings(theta, knots)
    with jax.named_scope("pg_Enter"):
        points = chart.enter(scene) if inverse else control_model.enter(theta, scene)
    for token in reversed(design.order) if inverse else design.order:
        points = advance(token, theta, points, knots, design, inverse=inverse, lookup=lookup)
    with jax.named_scope("pg_Output"):
        if display:
            return alt_output.apply(design.output, theta, points)
        rgb = stages.output(chart.close(points), theta[control_density.OUTPUT], limit_to_gamut=False)
    if inverse:
        with jax.named_scope("pg_Linear"):
            return warp_pipeline.undo_linear(theta, rgb)
    return rgb


def predict(theta, scene, *, mode, design, knots=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "output-dir", "selection", "previous"):
        parser.add_argument("--" + name, type=Path, required=name not in ("previous", "selection"))
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    # Use the same backend identity for compiled forward, loss and replay.
    from . import balance_integrated as backend
    workers = run.pin(args.shard)
    d = (backend.Design.read(run.read(args.selection)["next"][args.batch]) if args.selection
         else backend.ORDERS[args.batch])
    source = xyz.load_chart(args.chart)
    data = run.inputs(source, args.grade, args.mode, args.profile)[-1]
    starts, limit = (32, 750) if args.refine else (8, 250)
    winners = warp_fit.fit(d, data, args.mode, workers, starts, limit, model=backend)
    run.save(args.output_dir, dict(grade=args.grade.stem, mode=args.mode, design=d.fields(),
                                  winners=winners, chart=source.digest, starts=starts, limit=limit))
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
