"""Give B26 Precision a White tangent edit with a single 1,000-nit destination."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_color, b02_model, b02_tone, b10_fit, b13_fit, b22_fit
from . import b26_anchors as study, b26_model, b26_opendrt, b26_place, b26_view, control_landmarks, control_model
from . import f9_model, linear, metric
from .b26_model import controls, decode
from .b26_view import VIEW


# This is the original B02 White Contrast slot. Precision leaves it inactive.
CONTRAST = b02_model._BASE


@dataclass(frozen=True)
class Design(b26_model.Design):
    white_contrast: bool = True

    def __post_init__(self):
        super().__post_init__()
        if (self.white_contrast is not True or self.law != "precision"
                or abs(self.locations[7] - control_landmarks.neutral(1000.)) > 1.e-11):
            raise ValueError("Expected B26 Precision with White Contrast and 1,000-nit Tone")

    @property
    def key(self):
        return super().key + "-white"

    def fields(self):
        return dict(super().fields(), white_contrast=True)

    def mask(self, mode):
        active = super().mask(mode)
        active[CONTRAST] = True
        return active

    def names(self):
        names = list(super().names())
        names[CONTRAST] = "white_contrast"
        return tuple(names)


def entry(layouts, index):
    if index not in range(24, 30):
        raise ValueError("Expected a White Contrast layout")
    base = layouts["next"][index - 12]
    if base["index"] != index - 12 or base["dual"] or base["tone_nits"] != 1000.:
        raise ValueError("Expected the matched single-anchor layout")
    return dict(base, index=index, white=True, label="White Contrast, " + base["label"],
                design=dict(base["design"], white_contrast=True))


def design(row):
    d = Design.read(row["design"])
    if not row["legal"] or not row["white"] or row["dual"] or b26_place.Domain(d).hits():
        raise ValueError("Invalid White Contrast layout")
    return d


def prepare(theta, target, d):
    """Use B02's ±3-stop control on the existing T17 geometric tangent."""
    x, y, rates, slopes = b26_model.prepare(theta, target, d)
    return x, y, rates, slopes.at[3].multiply(jnp.exp2(theta[CONTRAST]))


def grade(theta, scene, *, design, display=False, inverse=False):
    knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, knots[0], design)
    color = b02_color.prepare(theta, curve, design.family, design.color, levels=design.saturation)
    color = color._replace(target=color.target.at[-1].set(design.regional_peak))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, design.family, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, color), inverse=inverse)

    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots, stage=stage)


def output(theta, scene, *, design):
    return grade(theta, scene, design=design, display=True)


def predict(theta, scene, *, mode, design):
    if mode == "xyz":
        return control_model.score_rgb(grade(theta, scene, design=design), mode)
    if mode != "aces":
        raise ValueError("Unknown chart mode")
    display = b26_opendrt.display_linear(output(theta, scene, design=design))
    return display @ linear.REC709_TO_XYZ_D65.T, metric.ucs(display)


render = jax.jit(predict, static_argnames=("mode", "design"))
render_ap1 = jax.jit(output, static_argnames=("design",))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)


def fit(args):
    layouts = run.read(args.layouts)
    d = design(entry(layouts, args.index))
    workers = run.pin(args.lane, 54)
    mode, grade = args.mode, args.grade
    rows, ref, info = b26_view.training(args.chart, grade, args.profile, mode, args.reference)
    scale = ref["pilot"]["loss"]
    if (info not in layouts["inputs"] or info["photo_count"] != 100 or layouts["view"] != VIEW
            or not 0. < scale < np.inf or (mode == "xyz" and ref.get("view") is not None)
            or d.mask(mode).sum() != 61 + 3 * (mode == "aces")
            or not np.allclose(decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10, rtol=0.)):
        raise ValueError("Invalid White Contrast settings, training data or pilots")
    fits = b10_fit.solve(d, mode, {grade.stem: (rows, scale)}, workers, study.BUDGET, b22_fit.TRAVEL_WEIGHT,
                         lambda *_: study.starts(d, mode, study.BUDGET), backend_factory=Backend,
                         reserve_factory=b13_fit.grade_reserve)
    return dict(index=args.index, view=VIEW, design=d.fields(), budget=study.BUDGET, mode=mode,
                inputs=[info], fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "profile", "grade", "layouts", "reference", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("index", "lane"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = parser.parse_args()
    run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
