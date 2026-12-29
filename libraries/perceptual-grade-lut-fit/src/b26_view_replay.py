"""Measure frozen OpenDRT fits on both charts and verify them with the release host."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_audit, b25_fit, b25_replay
from . import b26_display, b26_fit, b26_host, b26_model, b26_nine, b26_view as view, linear


def replay(args, design, grade, external, path):
    item = run.read(path)
    a02 = args.model == "a02"
    code = b25_a02.CODE if a02 else design.key
    if (item.get("unused") or item["view"] != view.VIEW or item["model"] != args.model
            or item["code"] != code or item["design"] != design.fields() or item["mode"] != "aces"
            or tuple(item["budget"]) != b25_fit.BUDGET or grade.stem != external.stem):
        raise ValueError(f"Unmatched OpenDRT fit for {grade.stem}")
    info = item["inputs"]
    row = b25_replay.replay(design, item["fit"], "aces", args.chart, grade, args.profile, info, engine=view,
                            starts=b25_a02.starts("aces") if a02 else None,
                            controls=b25_a02.controls if a02 else None)
    theta = b25_replay.settings(design, "aces", row["unit"], engine=view)
    row.update(inputs=info, host={})
    charts = []
    for chart, target_path, size in ((args.chart, grade, 256), (args.validation_chart, external, 512)):
        source, target, mass, meta = b22_fit.inputs(chart, target_path, args.profile, "aces", "photo", size)
        if size == 512:
            if info["chart_sha256"] == meta["chart_sha256"] or any(info[k] != meta[k] for k in b26_display.PROFILE):
                raise ValueError("Mismatched validation chart or profile")
            row["validation_inputs"] = meta
            row.update(b25_replay.errors(design, theta, "aces", source, target, mass, engine=view))
        scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
        rgb = view.render_ap1(theta, scene, design=design)
        row["host"].update(b26_host.verify(args.host, rgb, target, source, mass, row))
        charts.append(scene)
    return row, charts


def evaluate(args):
    run.pin(0, 8)
    a02 = args.model == "a02"
    if a02:
        design = b25_a02.DESIGN
    else:
        opened = run.read(args.open)
        base = run.read(args.a02)
        placement = opened["placement"]
        if placement.get("view") != (view.VIEW if args.model == "retrained" else None):
            raise ValueError("Incorrect landmark training view")
        if not placement["next"]:
            if not placement["blocked"] or not opened.get("skipped"):
                raise ValueError("Missing feasible placement")
            return dict(skipped=True, placement=placement, view=view.VIEW, layout=args.model)
        entry, = placement["next"]
        design = b26_fit.design(entry)
        if (base["view"] != view.VIEW or base["baseline"] != b25_a02.LABEL
                or base["design"] != b25_a02.DESIGN.fields() or tuple(base["budget"]) != b25_fit.BUDGET):
            raise ValueError("Expected matched OpenDRT A02_1000 baseline")
    names = {path.stem for path, _, _ in args.input}
    if len(args.input) != 7 or len(names) != 7 or (not a02 and set(base["grades"]) != names):
        raise ValueError("Expected seven distinct paired display grades")
    rows = {}
    for grade, external, path in args.input:
        row, charts = replay(args, design, grade, external, path)
        if not a02:
            ref = base["grades"][grade.stem]
            if any(row[k] != ref[k] for k in ("normalizer", "inputs", "validation_inputs")):
                raise ValueError("Mismatched display charts or OpenDRT pilot scale")
            scores = {k: ref[k] for k in b26_display.METRICS}
            row.update(a02=scores, a02_host=ref["host"], delta=b26_display.compare(row, scores),
                       a02_settings={k: ref[k] for k in ("start", "unit", "controls", "trials", "normalizer")})
        rows[grade.stem] = row
    if a02:
        return dict(view=view.VIEW, baseline=b25_a02.LABEL, grades=rows,
                    budget=b25_fit.BUDGET, design=design.fields())

    # Audit the invertible Grade without either display view or the forward-only Output.
    grades = list(rows.values())
    audit = b25_audit.audit(design, grades, np.vstack(charts), engine=b26_model, regional_shape=False)
    display = dict(skipped=False, baseline=b25_a02.LABEL, grades=grades, design=design.fields(),
                   audit=audit, budget=list(b25_fit.BUDGET))
    combined = b26_nine.compare(opened, display, run.read(args.references))
    return dict(combined, view=view.VIEW, layout=args.model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("a02", "fixed", "retrained"), required=True)
    for name in ("chart", "validation-chart", "profile", "host", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("a02", "open", "references"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--input", type=Path, nargs=3, action="append", required=True)
    args = parser.parse_args()
    run.save(args.output_dir, evaluate(args))


if __name__ == "__main__":
    main()
