"""Isolate Warp coordinates at the original nine-grade B25 landmark placement."""
import argparse
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b22_fit, b25_a02, b25_effective, b25_fit, b25_replay, b26_model as model
from .b25_saturation_fit import GRADES, layout


VARIANTS = ("precision", "exposure", "precision-exposure")
SCORES = ("fit", "holdout", "validation", "uniform_fit", "uniform_holdout", "uniform_validation")


def fit(args):
    name = args.grade.stem
    lane = GRADES.index(name) * len(VARIANTS) + VARIANTS.index(args.variant)
    workers = run.pin(lane, len(GRADES) * len(VARIANTS))
    selection = run.read(args.selection)
    d = model.design_from(layout(selection, "original"), args.variant)
    data, pilot, meta = b25_fit.training(args.chart, args.grade, args.profile, "xyz", args.reference)
    if (len(selection["inputs"]) != 9 or meta not in selection["inputs"] or meta["photo_count"] != 100
            or d.mask("xyz").sum() != 60):
        raise ValueError("Expected the original continuous B25 placement and matched training data")
    fitted = b25_fit.refit(d, model, "xyz", data, workers, pilot["pilot"]["loss"])
    row = b25_replay.replay(d, fitted, "xyz", args.chart, args.grade, args.profile, meta, engine=model)
    theta = b25_replay.settings(d, "xyz", row["unit"], engine=model)
    test, target, mass, info = b22_fit.inputs(args.validation_chart, args.validation_grade, args.profile,
                                              "xyz", "photo", 512)
    scores = b25_replay.errors(d, theta, "xyz", test, target, mass, engine=model)
    return dict(variant=args.variant, design=d.fields(), inputs=meta, budget=b25_fit.BUDGET,
                row=dict(row, inputs=info, **scores))


def record(theta, row, baseline):
    if (row["grade"] != baseline["grade"] or row["mode"] != "xyz" or row["inputs"] != baseline["inputs"]
            or row["normalizer"] != baseline["normalizer"] or len(row["trials"]) != b25_fit.BUDGET[0]
            or any(not 0. < baseline[k] < math.inf or not 0. <= row[k] < math.inf for k in SCORES)):
        raise ValueError("Unmatched fixed-layout validation or budget")
    delta = {k: 100. * (row[k] / baseline[k] - 1.) for k in SCORES}
    return dict(protection=float(theta[model.PROTECT]), protection_unit=row["unit"][model.PROTECT],
                against_a02=delta, **{k: row[k] for k in (*SCORES, "start", "unit", "trials")})


def collect(study, items):
    if [(i["row"]["grade"], i["variant"]) for i in items] != [(g, v) for g in GRADES for v in VARIANTS]:
        raise ValueError("Expected both open grades and all three Warp variants")
    grades = {}
    for index, name in enumerate(GRADES):
        frozen = b25_effective.frozen(study, name)
        base = frozen["b25"][0]
        baseline = frozen["a02"][2]
        rows = {key: record(*frozen[key][1:], baseline) for key in ("a02", "b25")}
        for item in items:
            row = item["row"]
            if row["grade"] != name:
                continue
            d = model.design_from(base, item["variant"])
            if (item["design"] != d.fields() or item["inputs"] != study["inputs"][index]
                    or tuple(item["budget"]) != b25_fit.BUDGET):
                raise ValueError("Changed B25 placement, training inputs or budget")
            theta = b25_replay.settings(d, "xyz", row["unit"], engine=model)
            rows[item["variant"]] = record(theta, row, baseline)
        grades[name] = dict(inputs=study["inputs"][index], validation_inputs=baseline["inputs"],
                            normalizer=baseline["normalizer"], rows=rows)
    return dict(baseline=b25_a02.LABEL, budget=b25_fit.BUDGET, design=base.fields(), grades=grades, eligible=False)


def summary(result):
    yield "# Warp changes at the nine-grade B25 layout"
    yield ""
    yield ("Diagnostic only. These fits cannot enter selection. The landmarks stay fixed while all 60 Grade "
           "controls refit with the original four exposure starts, 200-step limit and travel cost. Precision "
           "squares the optimizer coordinate before logarithmic Neutral Protection decoding. Exposure halves "
           "the Warp exposure range. The unit column shows the fitted coordinate before decoding.")
    yield ""
    yield ("Errors are raw MSE. Percentages compare each result with A02_1000 using the same grade, chart "
           "and weighting. The A02_1000 and continuous B25 rows use their saved training winners.")
    for name, grade in result["grades"].items():
        yield ""
        yield "## " + name
        yield ""
        yield "| Model | Neutral Protection | Unit | Train | Holdout | 512 | Uniform train | Uniform holdout | Uniform 512 |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for key, row in grade["rows"].items():
            scores = " | ".join(f"{row[k]:.6g} ({row['against_a02'][k]:+.2f}%)" for k in SCORES)
            yield f"| {key} | {row['protection']:.6g} | {row['protection_unit']:.6f} | {scores} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--row", type=Path, action="append")
    for key in ("study", "selection", "chart", "grade", "profile", "reference", "validation-chart",
                "validation-grade", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.row:
        result = collect(run.read(args.study), [run.read(path) for path in args.row])
        run.save(args.output_dir, result)
        (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n")
    else:
        run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
