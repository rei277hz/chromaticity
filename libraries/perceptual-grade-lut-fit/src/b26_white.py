"""Give B26 Precision a White tangent edit with a single 1,000-nit destination."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b13_fit, b22_fit, b26_anchors as study, b26_place, b26_view
from .b26_view import VIEW
from .b26_white_model import (
    Backend, CONTRAST, Design, controls, decode, grade, output, predict, prepare, render, render_ap1,
)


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
