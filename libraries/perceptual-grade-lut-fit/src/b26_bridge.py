"""Matched open-XYZ refits between A02_1000 and B25. Diagnostic use only."""
import argparse
from dataclasses import asdict, dataclass
from functools import cached_property
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_color, b02_model, b02_tone, b10_fit, b15_model
from . import b22_fit, b25_a02, b25_fit, b25_follow_model, b25_model, b25_replay
from . import control_appearance as app, control_model, f9_model
from .b25_saturation_fit import GRADES


# Each bit selects the B25 version of a mechanism. Additional cells change
# one group of landmarks back to A02 at the common-domain B25 endpoint.
TONE, LAYOUT, REGIONAL, OPEN = 1, 2, 4, 8
LANDMARKS = ((0, 1, 7), (2, 3, 4, 8), (6,), (10,))
SHOULDER = [app.STRENGTH, app.KNEE, app.SLOPE]


@dataclass(frozen=True)
class Design(b25_model.Design):
    cell: int = 0
    response_reserve = False

    @property
    def key(self):
        return f"B26-bridge-{self.cell:02d}"

    @property
    def flags(self):
        return min(self.cell, 15)

    @property
    def order(self):
        return "XT" + ("F" if self.flags & REGIONAL else "") + "BNS" + ("" if self.flags & OPEN else "C") + "E"

    def fields(self):
        return dict(super().fields(), cell=self.cell)

    def mask(self, mode):
        if mode != "xyz":
            raise ValueError("The bridge is only defined on open grades")
        active = super().mask(mode)
        active[-2] = bool(self.flags & REGIONAL)
        active[SHOULDER] = not self.flags & OPEN
        return active

    @cached_property
    def origin(self):
        z = super().origin.copy()
        if not self.flags & OPEN:
            z[SHOULDER] = b25_a02.DESIGN.origin[SHOULDER]
        return z

    def decode_controls(self, theta, z, active):
        values = super().decode_controls(theta, z, active)
        if not self.flags & REGIONAL:
            values = values.at[app.FOLLOW].set(2. * z[app.FOLLOW] - 1.)
        if not self.flags & OPEN:
            # B22 reuses these indices for Output. Here only the A02 Grade
            # shoulder owns them, including the original coupled slope range.
            a = b25_a02.DESIGN
            original = f9_model.decode(z[:-3], a.mask("xyz"), a)
            idx = jnp.asarray(SHOULDER)
            values = values.at[idx].set(original[idx])
        return values


def design(base, cell):
    if cell not in range(16 + len(LANDMARKS)):
        raise ValueError("Unknown bridge cell")
    loc = list(base.locations)
    previous = b25_a02.DESIGN.locations
    loc[5] = previous[5]
    for indices in LANDMARKS if cell < 16 and not cell & LAYOUT else LANDMARKS[cell - 16:cell - 15] if cell >= 16 else ():
        for i in indices:
            loc[i] = previous[i]
    return Design(**dict(asdict(base), locations=tuple(loc)), cell=cell)


def predict(theta, scene, *, mode, design):
    if mode != "xyz":
        raise ValueError("Open-XYZ diagnostic only")
    knots = alt_order_knots.knots(design.locations)
    curve = (b15_model.prepare(theta, knots[0], "T17") if design.flags & TONE
             else f9_model._spline(theta, knots[0], 1.))
    if design.flags & REGIONAL:
        regional = b02_color.prepare(theta, curve, 12, 7, levels=design.saturation)
        regional = regional._replace(target=regional.target.at[-1].set(design.regional_peak))

    def stage(token, active, points, knots, design, *, inverse):
        if token == "T":
            if design.flags & REGIONAL:
                return b02_tone.apply(active, points, curve, 12)
            return b25_follow_model.apply_tone_follow(active, points, curve)
        if token == "F":
            return b02_model.advance(token, active, points, knots, design, prepared=(curve, regional))
        return f9_model.advance(token, active, points, knots, design.base)

    rgb = f9_model.grade(theta, scene, design=design, knots=knots, stage=stage)
    return control_model.score_rgb(rgb, mode)


decode = b25_model.decode
render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)


def reserve(d, mode, scale):
    penalty = b10_fit.Reserve(d, mode, scale)
    if not d.flags & REGIONAL:
        penalty.low[app.FOLLOW] = penalty.high[app.FOLLOW] = .12
    return penalty


def run_fit(args):
    workers = run.pin(2 * args.cell + GRADES.index(args.grade.stem), 40)
    selection = run.read(args.selection)
    d = design(b25_model.Design.read(selection["next"][0]["design"]), args.cell)
    data, pilot, info = b25_fit.training(args.chart, args.grade, args.profile, "xyz", args.reference)
    if info not in selection["inputs"] or info["photo_count"] != 100:
        raise ValueError("Unexpected B26 training profile")
    if not np.allclose(decode(d.origin, d.mask("xyz"), d), d.reset, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Non-neutral bridge reset")
    fit = b10_fit.solve(d, "xyz", {"xyz": (data, pilot["pilot"]["loss"])}, workers, b25_fit.BUDGET,
                        b22_fit.TRAVEL_WEIGHT, lambda *_: list(b25_fit.starts(d, "xyz")),
                        backend_factory=Backend, reserve_factory=reserve)["xyz"]
    winner = decode(np.array(fit["unit"]), d.mask("xyz"), d)
    values = dict(cell=args.cell, grade=args.grade.stem, design=d.fields(), inputs=info, fit=fit)
    for size, path, grade in ((256, args.chart, args.grade), (512, args.validation_chart, args.validation_grade)):
        source, target, mass, meta = b22_fit.inputs(path, grade, args.profile, "xyz", "photo", size)
        if meta["grade"] != info["grade"] or meta["weights_sha256"] != info["weights_sha256"]:
            raise ValueError("Unpaired bridge replay")
        if size == 512:
            values["validation_inputs"] = meta
        scores = b25_replay.errors(d, winner, "xyz", source, target, mass, engine=Backend)
        values.setdefault("scores", {}).update(scores)
    if not np.isclose(values["scores"]["fit"], fit["loss"], rtol=1.e-6):
        raise ValueError("Bridge fit differs from replay")
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "grade", "profile", "reference", "selection", "validation-chart", "validation-grade", "output-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--cell", type=int, required=True)
    args = p.parse_args()
    run.save(args.output_dir, run_fit(args))


if __name__ == "__main__":
    main()
