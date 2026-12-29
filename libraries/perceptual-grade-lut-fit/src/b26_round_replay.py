"""Replay long fits on the 256 chart and validate frozen settings separately on 512."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_audit, b25_replay
from . import b26_display, b26_host, b26_model, b26_place, b26_view as view, linear
from .b26_round_fit import BUDGET, candidate


def _check_inputs(args, infos):
    pairs = tuple((Path(path).stem, mode) for path, mode in args.input)
    b26_place.check_grades(pairs, all_grades=True)
    if (pairs != tuple((r["grade"], r["mode"]) for r in infos)
            or any(r["objective"] != "photo" or r["photo_count"] != 100
                   or any(r[k] != infos[0][k] for k in (*b26_display.PROFILE, "chart_sha256")) for r in infos)):
        raise ValueError("Mismatched nine-grade chart, profile or grade order")


def _host(host, d, theta, scene, source, target, mass, scores):
    rgb = view.render_ap1(theta, scene, design=d)
    return b26_host.verify(host, rgb, target, source, mass, scores)


def evaluate(args):
    """Keep 512 data out of both training-start selection and layout selection."""
    selection = run.read(args.selection) if args.selection else None
    d = candidate(args.model, selection, args.index)
    if d is None:
        return dict(unused=True)
    a02 = args.model == "a02"
    if a02:
        code, label = b25_a02.CODE, b25_a02.LABEL
    else:
        entry = selection["next"][args.index]
        code, label = d.key, entry["label"]
        expanded = entry["expanded"] if args.model == "continuous" else selection["expanded"]
        domain = partial(b26_place.Domain, widening=expanded)

    rows, inputs = [], []
    scene = None
    for path, mode in args.input:
        grade = Path(path)
        item = run.read(args.fits / (grade.stem + ".json"))
        if (item.get("unused") or item["view"] != view.VIEW or item["model"] != args.model
                or item["code"] != code or item["design"] != d.fields() or item["mode"] != mode
                or tuple(item["budget"]) != BUDGET or not 0. < item["fit"]["normalizer"] < np.inf):
            raise ValueError(f"Unmatched long fit for {grade.stem}")
        info = item["inputs"]
        row = b25_replay.replay(d, item["fit"], mode, args.chart, grade, args.profile, info,
                                engine=view, budget=BUDGET, starts=b25_a02.starts(mode) if a02 else None,
                                controls=b25_a02.controls if a02 else None)
        row["host"] = {}
        if mode == "aces":
            source, target, mass, meta = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 256)
            if meta != info:
                raise ValueError("Changed OpenDRT replay inputs")
            if scene is None:
                scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
            theta = b25_replay.settings(d, mode, row["unit"], engine=view)
            row["host"] = _host(args.host, d, theta, scene, source, target, mass, row)
        rows.append(row)
        inputs.append(info)
    _check_inputs(args, inputs)
    result = dict(view=view.VIEW, model=args.model, code=code, label=label, budget=BUDGET,
                  inputs=inputs, design=d.fields(), grades=rows)
    if not a02:
        if inputs != selection["inputs"]:
            raise ValueError("Changed B26 landmark training inputs")
        # All nine grades share the same source chart. Include every signed pixel
        # in the inverse audit, even those excluded from the display scores.
        result["audit"] = b25_audit.audit(d, rows, scene, engine=b26_model, domain_factory=domain)
    return result


def validate(args):
    """Consume only frozen winner settings. The training replay owns start selection."""
    record = run.read(args.replay)
    if record.get("unused"):
        return record
    _check_inputs(args, record["inputs"])
    a02 = record["model"] == "a02"
    d = b25_a02.DESIGN if a02 else b26_model.Design.read(record["design"])
    if (record["view"] != view.VIEW or tuple(record["budget"]) != BUDGET or record["design"] != d.fields()
            or (args.model is not None and args.model != record["model"])
            or record["code"] != (b25_a02.CODE if a02 else d.key)
            or not a02 and (record["model"] not in ("continuous", "rounded") or d.law != "precision")):
        raise ValueError("Mismatched frozen OpenDRT replay")
    results = {}
    for (path, mode), row, prior in zip(args.input, record["grades"], record["inputs"], strict=True):
        grade = Path(path)
        source, target, mass, info = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 512)
        if (grade.stem != row["grade"] or mode != row["mode"] or info["chart_sha256"] == prior["chart_sha256"]
                or any(info[k] != prior[k] for k in (*b26_display.PROFILE, "grade", "mode", "objective"))):
            raise ValueError(f"Changed validation inputs for {grade.stem}")
        theta = b25_replay.settings(d, mode, row["unit"], engine=view)
        scores = b25_replay.errors(d, theta, mode, source, target, mass, engine=view)
        scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
        host = _host(args.host, d, theta, scene, source, target, mass, scores) if mode == "aces" else {}
        scores.update(inputs=info, validation_host=host)
        if not a02:
            scores["roundtrip"], _ = b25_audit._roundtrip(d, theta, scene, engine=b26_model)
        results[grade.stem] = scores
    _check_inputs(args, [row["inputs"] for row in results.values()])
    return dict(view=view.VIEW, design=d.fields(), grades=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "host", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fits", type=Path)
    group.add_argument("--replay", type=Path)
    parser.add_argument("--model", choices=("a02", "continuous", "rounded"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--input", action="append", nargs=2, required=True)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.index < 0 or args.fits and (not args.model or (args.model != "a02" and not args.selection)):
        parser.error("Expected a nonnegative index, model and matching B26 selection for 256 replay")
    run.pin(args.index, 8)
    run.save(args.output_dir, validate(args) if args.replay else evaluate(args))


if __name__ == "__main__":
    main()
