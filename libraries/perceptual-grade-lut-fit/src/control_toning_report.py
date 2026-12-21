"""Assemble the five cached Tone/Toning replays and choose a practical design."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_html, control_report, control_scores as scores, control_sweeps
from . import control_toning as model, control_toning_html as html, control_toning_replay as replay
from . import control_toning_select as select, full, full_search


def choose(ranking):
    available = [r for r in ranking if r["practical"] and not r["regressions"] and not r["folds"]]
    if not available:
        raise ValueError("No eligible design, check baseline replay and fold diagnostics")
    best = min(available, key=lambda r: r["mean_change_pct"]["holdout"])
    limit = 1.01 * (100. + best["mean_change_pct"]["holdout"])
    for row in ranking:
        row["in_band"] = row in available and 100. + row["mean_change_pct"]["holdout"] <= limit
    chosen = min((r for r in ranking if r["in_band"]),
                 key=lambda r: (r["controls"]["xyz"], r["mean_change_pct"]["holdout"], r["design"]))
    return {"best": ranking[0]["design"], "best_practical": best["design"], "recommended": chosen["design"]}


def _typical(values):
    usable = [x for x in values if x is not None]
    return float(np.median(usable)) if usable else None


def diagnostics(row, design, targets, *, practical=select.practical):
    entries = [t["designs"][design.key] for t in targets.values()]
    winners = [e["winner"] for e in entries]
    row["practical"] = bool(practical(design))
    row["folds"] = [name for name, w in zip(targets, winners, strict=True) if not w["screen"]["passed"]]
    row["termination"] = dict(Counter(s["termination"] for e in entries for s in e["starts"]))
    row["bound_hits"] = dict(Counter(n for w in winners for side in (w["bounds"] or {}).values() for n in side))
    row["overlap"] = {k: {label: _typical(w["overlap"][k][label] for w in winners)
                          for label in winners[0]["overlap"][k]} for k in winners[0]["overlap"]}
    row["mapped"] = {}
    for part in scores.PARTS:
        regions = []
        for i, lower in enumerate(replay.REGIONS):
            groups = [w["mapped"][part]["regions"][i] for w in winners]
            mass = sum(g["mass"] for g in groups)
            regions.append({
                "lower": float(lower), "mass": mass / len(winners),
                "loss_share": sum(g["mass"] * (g["loss"] or 0.) / w[part]["loss"]
                                  for g, w in zip(groups, winners, strict=True)) / len(winners),
                "mean_residual": (sum(g["mass"] * np.array(g["mean_residual"]) for g in groups
                                       if g["mass"]) / mass).tolist() if mass else None,
            })
        row["mapped"][part] = {
            "regions": regions,
            "mean_abs_weight": np.mean([w["mapped"][part]["mean_abs_weight"] for w in winners], axis=0).tolist(),
        }
    if getattr(design, "omit", ()):
        parent = replace(design, omit=()).key
        row["removal"] = {"parent": parent, "controls": [design.names()[i] for i in design.omit]}
        for part in scores.PARTS:
            row["removal"][part] = float(np.mean([
                scores.change(t["designs"][parent]["winner"][part]["loss"], w[part]["loss"])
                for w, t in zip(winners, targets.values(), strict=True)
            ]))


def _paired(targets, designs):
    factors = [
        ("Cubic interpolation", "family", "linear", "cubic"),
        ("Broad overlapping controls", "family", "linear", "broad"),
        ("Share revised locations with Tone", "shared", False, True),
        ("Color-dependent response", "responsive", False, True),
        ("Select by H–K", "select_m", False, True),
        ("Restore H–K brightness", "preserve_m", False, True),
        ("Tone colors before Black Level", "before_lift", False, True),
    ]
    factors.extend((html.SHAPES[name], "shape", "current", name) for name in model.SHAPES[1:])
    # Compare only changes that were actually refitted, omitting capacity
    # probes and ablations from the ordinary response comparisons.
    result = {}
    for factor in factors:
        # Start with the constrained side of each pair. Only specific grids
        # allow shared Tone destinations or the broad set of controls.
        _, field, before, after = factor
        paired = []
        for d in designs:
            if d.omit or getattr(d, field) != after or (d.capacity and after != "rich"):
                continue
            reference = replace(d, **{field: before})
            if reference in designs:
                paired.extend((reference, d))
        if paired:
            result.update(scores.comparisons(targets, SimpleNamespace(DESIGNS=paired, FACTORS=[factor])))
    return result


def _moves():
    # Sample the rising side of each control. At the exact peak a broad
    # control can have zero derivative and hide the color-dependent response.
    ab = np.array([[0., 0.], [22., 8.], [-22., -8.], [2., -28.]])
    moves = []
    for family in ("linear", "cubic", "broad"):
        d = model.Design(family=family)
        for i, name in enumerate(("Shadows", "Midtones", "White", "Highlights")):
            j = float(model.GRID[2 * i + 1])
            rows = np.column_stack((np.full(len(ab), j), ab))
            for axis in range(2):
                settings = np.tile(model.NEUTRAL, (17, 1))
                settings[:, model.COLOR[i, axis]] = np.linspace(-12., 12., 17)
                views = []
                for responsive in (False, True):
                    chosen = replace(d, responsive=responsive)
                    data = np.concatenate([select._tint(rows, theta, design=chosen) for theta in settings])
                    swatches = control_sweeps._measure(data)
                    for sample, point in zip(swatches, data, strict=True):
                        sample.update(a=float(point[1]), b=float(point[2]))
                    views.append([swatches[j:j + len(rows)] for j in range(0, len(swatches), len(rows))])
                moves.append({"label": f"{family.title()} · {name} {'ab'[axis]}", "j": j, "views": views})
    return moves


def _tone_moves():
    moves = []
    for name, shape, index in (
        ("Remap Fit", "extended", model.FIT),
        ("Shadow Fit", "softness", model.FIT),
        ("Highlight Fit", "softness", model.HIGH_FIT),
        ("Midtone Contrast", "midtone", model.TANGENTS.start),
        ("Shadow Contrast", "regional", model.TANGENTS.start),
        ("White Contrast", "regional", model.TANGENTS.start + 1),
    ):
        design = model.Design(shape=shape)
        steps = np.arange(-2., 4.1 if index <= model.HIGH_FIT else 2.1, .25)
        views = []
        for mid, peak in ((design.reset[10], design.reset[11]), (65., 2500.)):
            theta = design.reset.copy()
            theta[[10, 11]] = mid, peak
            samples = []
            for step in steps:
                theta[index] = step
                value, derivative = replay._curve_jit(replay.RAMP_J, theta, design)
                samples.append([value.tolist(), derivative.tolist()])
            views.append(samples)
        moves.append({"label": name, "steps": steps.tolist(), "views": views})
    return moves


def describe(design, phase):
    active = design.mask("aces")
    controls = design.names()
    return {**design.fields(), "phase": phase, "label": html.label(design),
            "level_j": model.GRID[list(design.levels)].tolist(),
            "level_nits": model.nits(model.GRID[list(design.levels)]).tolist(),
            "nominal_tone_nits": model.nits(100. * design.target[1:]).tolist(),
            "controls": list(controls), "reset": design.reset.tolist(),
            "active_count": int(active.sum()),
            "tint_basis": np.asarray(model.tint_weights(replay.RAMP_J, design)).T.tolist()}


def metrics(report, designs, *, study, model, factors, practical, count=None, selection=choose):
    targets = report["targets"]
    report.update(study=study, dataset="shadow", baseline=model.BASELINE.key,
                  metric="Photo-weighted squared modCAM16 UCS delta E",
                  residuals="Candidate minus target in J', a', b', row-major",
                  search={"start_count": model.STARTS, "seed": full_search.SEED,
                          "max_iterations": full_search.MAX_ITERATIONS, "correction_pairs": full_search.MEMORY,
                          "fixed": {**full.FIXED_SETTINGS, "peak_nits": 1000, "direction": "forward",
                                    "warp": model.PARENT.key, "black_compression_nits": 0.},
                          "selection": "Minimum training loss over matched starts and exact reset"},
                  ramp={"j": replay.RAMP_J.tolist(), "nits": replay.RAMP_NITS.tolist()},
                  contributions=scores.contributions(targets, model.BASELINE.key),
                  stock_holdout=scores.stock_errors(targets),
                  ranking=scores.rank(targets, model, list(designs.values()), count=count),
                  factors=factors)
    control_report.summarize_starts(report)
    for row in report["ranking"]:
        diagnostics(row, designs[row["design"]], targets, practical=practical)
    report.update(selection(report["ranking"]))


def summarize(report, designs):
    metrics(report, designs, study="tone-toning", model=model, practical=select.practical,
            factors=_paired(report["targets"], list(designs.values())))
    report["moves"] = _moves()
    report["tone_moves"] = _tone_moves()
    return report


def merge(targets, incoming):
    if not targets:
        targets.update(incoming)
        return
    if targets.keys() != incoming.keys():
        raise ValueError("Mismatched grade sets")
    for name, target in targets.items():
        extra = incoming[name]
        if (extra["target_sha256"] != target["target_sha256"] or extra["mode"] != target["mode"]
                or extra["designs"].keys() & target["designs"].keys()):
            raise ValueError(f"Stale or repeated replay for {name}")
        target["cpu_usage"].update(extra["cpu_usage"])
        target["designs"].update(extra["designs"])
        target["holdout_ramp_ucs"]["fitted"].update(extra["holdout_ramp_ucs"]["fitted"])


def main(*, phases=select.PHASES, read_design=model.Design.read, read_batches=select.batches_from,
         describe=describe, summarize=summarize, explore=html.explore):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--round", type=Path, action="append", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.selection.read_text())
    report = {"targets": {}, "designs": {}, "selection": selection}
    designs = {}
    for phase, path in zip(phases, args.round, strict=True):
        data = json.loads((path / "metrics.json").read_text())
        if phase != data["phase"]:
            raise ValueError("Unexpected Toning round")
        for field in ("chart_sha256", "weights", "coverage"):
            if report.setdefault(field, data[field]) != data[field]:
                raise ValueError(f"Stale {field} in {phase}")
        for key, fields in data["designs"].items():
            d = read_design(fields)
            if key != d.key or key in designs:
                raise ValueError("Unexpected or duplicate design in replay")
            designs[key] = d
            report["designs"][key] = describe(d, phase)
        merge(report["targets"], data["targets"])
        for name in data["targets"]:
            shutil.copytree(path / name, output / name, dirs_exist_ok=True)
    expected = {key: read_design(row["design"]) for key, row in selection["training"].items()}
    expected.update({d.key: d for batch in read_batches(selection) for d in batch})
    if designs != expected:
        raise ValueError("Replay does not cover the selected designs")
    for key, row in selection["training"].items():
        for name, g in row["grades"].items():
            winner = report["targets"][name]["designs"][key]["winner"]
            if not np.isclose(g["loss"], winner["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError(f"Training selection drifted for {key} / {name}")
    summarize(report, designs)
    (output / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    page = control_html.page(report, extra=explore(report))
    (output / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
