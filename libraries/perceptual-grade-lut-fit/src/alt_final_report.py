"""Replay both independently trained sets of original finalists on the same chart pixels."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_diagnostics, alt_final_summary, alt_model as model, alt_order_report, alt_order_run as run
from . import alt_select, alt_validate, alt_warp, chart_fit, chart_weights, full, linear, xyz


def uniform_settings(trial, design, mode, digest, grade):
    if (trial["chart"] != digest or trial["target"] != sha256(grade.read_bytes()).hexdigest()
            or trial["grade"] != grade.stem or trial["mode"] != mode or trial["design"] != design.fields()
            or sorted(s["start"] for s in trial["starts"]) != list(range(model.REFINE_STARTS))):
        raise ValueError("Unmatched uniform fit")
    theta = np.asarray(trial["theta"], dtype=float)
    if (theta.shape != design.reset.shape or not np.isfinite(theta).all()
            or not model.PARENT.certified(theta[full.WARP])):
        raise ValueError("Invalid uniform winner")
    return trial["start"], theta


def score(args):
    selection = alt_select.designs("refine", run.read(args.selection))
    if args.batch >= len(selection):
        return None
    run.pin(args.batch, 16)
    design = selection[args.batch]
    key = design.key
    source = xyz.load_chart(args.chart)
    study = run.read(args.photo)
    if (study["chart_sha256"] != source.digest or source.size != 256
            or study["search"]["starts"] != model.REFINE_STARTS
            or study["search"]["max_iterations"] != model.REFINE["max_iterations"]
            or [d.key for d in selection] != list(study["designs"])):
        raise ValueError("Expected matched photo finalists")
    validation = xyz.load_chart(args.validation)
    if validation.size != 512 or validation.digest == source.digest:
        raise ValueError("Expected an independent validation chart")
    weights_512, _ = chart_weights.load_profile(args.validation_profile, validation)
    scenes = [chart.pixels @ linear.XYZ_D65_TO_AP1.T for chart in (source, validation)]
    info = {**study["designs"][key], "key": key,
            "controls": {mode: int(design.mask(mode).sum()) for mode in ("xyz", "aces")}}
    result = {"chart": source.digest, "validation_chart": validation.digest,
              "batch": args.batch, "design": info, "targets": {}}
    for path, mode, profile in args.input:
        grade = Path(path)
        name = grade.stem
        trial = run.read(args.trials / (name + ".json"))
        if not alt_select.applies(design, mode):
            if trial is not None:
                raise ValueError("Unexpected open fit of an Output-only variant")
            result["targets"][name] = None
            continue
        target = study["targets"][name]
        entry = target["designs"][key]
        if (target["mode"] != mode or target["target_sha256"] != trial["target"]
                or target["weights"]["weights_sha256"] != sha256(Path(profile).read_bytes()).hexdigest()):
            raise ValueError("Unmatched photo target or weighting")
        frozen = {"photo": alt_validate.frozen_settings(entry, design),
                  "uniform": uniform_settings(trial, design, mode, source.digest, grade)}
        graded, _, keep, weights, _ = run.inputs(source, grade, mode, Path(profile))
        coords = chart_fit.target_coordinates(graded[keep], mode)
        other = args.validation_grades / grade.name
        graded_512 = xyz.read_image(other, validation.size)
        values = {}
        for objective, (start, theta) in frozen.items():
            _, moved = model.render(theta, scenes[0], mode=mode, design=design)
            error = np.zeros_like(scenes[0])
            error[keep] = np.asarray(moved)[keep] - coords
            parts = {part: alt_order_report.statistics(error, keep, weights["photo"], half)
                     for part, half in zip(("fit", "holdout"), source.halves(), strict=True)}
            loss = trial["loss"] if objective == "uniform" else entry["winner"]["fit"]["loss"]
            if (not np.isfinite(error).all()
                    or not np.isclose(parts["fit"][objective]["loss"], loss, rtol=1.e-6, atol=1.e-9)):
                raise ValueError(f"Training replay mismatch for {name} / {key} / {objective}")
            if objective == "uniform":
                screens = alt_diagnostics.measure(theta, design, scenes[0][keep], mode, error[keep],
                                                  weights["uniform"][keep], None)["screens"]
            else:
                screens = entry["winner"]["screens"]
                if not np.isclose(parts["holdout"]["photo"]["loss"], entry["winner"]["holdout"]["loss"],
                                  rtol=1.e-6, atol=1.e-9):
                    raise ValueError("Photo holdout replay mismatch")
            measured = alt_validate.score_target(validation, scenes[1], graded_512, weights_512, mode,
                                                 {key: design}, {key: (start, theta)})
            check = measured["designs"][key]
            physical = alt_warp.physical(dict(design.edits).get("warp", ()), theta)
            settings = {k: float(v) for k, v, on in zip(design.names(), physical, design.mask(mode), strict=True) if on}
            values[objective] = {**parts, "start": start, "settings": settings, "screens": screens,
                                 "passed": all(s["passed"] for s in screens.values()),
                                 "validation": {"photo": check["weighted"]["full"], "uniform": check["unweighted"]}}
        values["uniform"]["starts"] = trial["starts"]
        result["targets"][name] = {"mode": mode, "target_sha256": trial["target"],
                                   "validation_sha256": sha256(other.read_bytes()).hexdigest(),
                                   "validation_retained": measured["retained"], "values": values}
    return result


def collect(results):
    rows = [r for r in results if r is not None]
    if (not rows or rows[0]["design"]["key"] != model.BASELINE.key
            or [r["batch"] for r in rows] != list(range(len(rows)))
            or len({r["design"]["key"] for r in rows}) != len(rows)
            or len({(r["chart"], r["validation_chart"]) for r in rows}) != 1
            or any(r["targets"].keys() != rows[0]["targets"].keys() for r in rows)):
        raise ValueError("Mismatched finalist results")
    ref = model.DEFAULT_ORDER
    codes = [ref, *(f"F{i}" for i in range(2, len(rows) + 1))]
    designs = {name: r["design"] for name, r in zip(codes, rows, strict=True)}
    targets = {}
    for name, base in rows[0]["targets"].items():
        meta = {k: v for k, v in base.items() if k != "values"}
        orders = {}
        for code, r in zip(codes, rows, strict=True):
            grade = r["targets"][name]
            if grade is None:
                info = r["design"]
                if meta["mode"] != "xyz" or info["order"] != ref or set(info["groups"]) != {"output"}:
                    raise ValueError("Missing active finalist grade")
                orders[code] = orders[ref]
            elif any(grade[k] != v for k, v in meta.items()):
                raise ValueError("Inconsistent finalist target")
            else:
                orders[code] = grade["values"]
        targets[name] = {**meta, "orders": orders}
    report = alt_final_summary.summarize(targets, designs)
    return {**report, "chart": rows[0]["chart"], "validation_chart": rows[0]["validation_chart"],
            "starts": model.REFINE_STARTS, "max_iterations": model.REFINE["max_iterations"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "selection", "photo", "trials", "validation", "validation-grades",
                 "validation-profile", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=name == "output-dir")
    parser.add_argument("--input", action="append", nargs=3)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--result", action="append", type=Path)
    args = parser.parse_args()
    if args.result:
        data = collect([run.read(p) for p in args.result])
        run.save(args.output_dir, data, "report.json")
        (args.output_dir / "summary.md").write_text(alt_final_summary.markdown(data))
    else:
        run.save(args.output_dir, score(args))


if __name__ == "__main__":
    main()
