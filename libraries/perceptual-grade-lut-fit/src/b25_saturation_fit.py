"""Fit open grades while holding the original continuous B25 landmarks fixed."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b25_fit, b25_model, b25_saturation_model as model


GRADES = ("ev0-rgc-5219", "ev0-rgc-8547")


def layout(selection, variant):
    entry, = selection["next"]
    d = b25_model.Design.read(entry["design"])
    return d if variant == "original" else model.design_from(d, variant)


def fit(args):
    selection = run.read(args.selection)
    d = layout(selection, args.variant)
    # Keep the original variants' lane allocation for the historical study.
    variants = (model.LGG,) if args.variant == model.LGG else model.PIVOT_VARIANTS
    lane = variants.index(args.variant) * len(GRADES) + GRADES.index(args.grade.stem)
    workers = run.pin(lane, len(variants) * len(GRADES))
    rows, pilot, info = b25_fit.training(args.chart, args.grade, args.profile, "xyz", args.reference)
    if info not in selection["inputs"] or info["photo_count"] != 100:
        raise ValueError("Expected the original continuous B25 training chart and 100-scene weights")
    result = b25_fit.refit(d, model, "xyz", rows, workers, pilot["pilot"]["loss"])
    return dict(inputs=info, mode="xyz", variant=args.variant, code=d.key,
                design=d.fields(), budget=b25_fit.BUDGET, fit=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile", "reference", "selection", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variant", choices=model.VARIANTS, required=True)
    args = p.parse_args()
    run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
