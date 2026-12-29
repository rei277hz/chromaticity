"""B26 attribution of the open XYZ fit gap across four crossed changes."""
import argparse
from itertools import combinations
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean


BASELINE = "A02_1000"
ORIGINAL = "B25 Original (continuous)"
GRADES = ("ev0-rgc-5219", "ev0-rgc-8547")
BUDGET = [4, 200]
SPLITS = ("fit", "holdout", "validation")
FACTORS = {1: "T17", 2: "Landmarks", 4: "Regional", 8: "Remove shoulder"}
REVERT = {"Tone": (0, 1, 7), "Toning": (2, 3, 4, 8), "Black endpoint": (6,), "Saturation pivot": (10,)}
CELLS = range(16 + len(REVERT))


def _label(mask):
    return " × ".join(name for bit, name in FACTORS.items() if mask & bit)


def factorial(cells, native_a02, native_b25):
    """Allocate the full refitted MSE gap in percentage points of native A02.

    A Möbius transform gives each interaction relative to the all-A02 corner.
    Dividing each dividend among its members is the mean over the 24 orders.
    """
    if (len(cells) != len(CELLS) or native_a02 <= 0.
            or not all(isfinite(x) and x >= 0. for x in (*cells, native_a02, native_b25))):
        raise ValueError("Expected twenty nonnegative finite MSEs and positive A02 MSE")
    gaps = [100. * (x / native_a02 - 1.) for x in cells]
    native = 100. * (native_b25 / native_a02 - 1.)
    terms = gaps[:16]
    for bit in FACTORS:
        for mask in range(16):
            if mask & bit:
                terms[mask] -= terms[mask ^ bit]
    shapley = {}
    conditional = {}
    for bit, name in FACTORS.items():
        shapley[name] = fsum(terms[m] / m.bit_count() for m in range(16) if m & bit)
        conditional[name] = {str(m): gaps[m | bit] - gaps[m] for m in range(16) if not m & bit}
    pairwise = {}
    for a, b in combinations(FACTORS, 2):
        pairwise[_label(a | b)] = {
            str(m): gaps[m | a | b] - gaps[m | a] - gaps[m | b] + gaps[m]
            for m in range(16) if not m & (a | b)
        }
    contributions = {"A02 domain": gaps[0], **shapley, "B25 response reserve": native - gaps[15]}
    if not isclose(fsum(contributions.values()), native, abs_tol=1.e-9, rel_tol=1.e-10):
        raise ValueError("Contributions do not reconstruct the native gap")
    return dict(a02=native_a02, b25=native_b25, native_gap=native, cell_gaps=gaps,
                contributions=contributions, conditional=conditional, pairwise=pairwise,
                dividends={_label(m): terms[m] for m in range(1, 16)},
                reversions={name: gaps[i] - gaps[15] for i, name in enumerate(REVERT, 16)})


def _design(a, b, i):
    locations = b["locations"].copy()
    locations[5] = a["locations"][5]
    for j, indices in enumerate(REVERT.values()):
        if (i < 16 and not i & 2) or i == 16 + j:
            for index in indices:
                locations[index] = a["locations"][index]
    return dict(b, cell=i, locations=locations)


def _equal(left, right):
    if not isclose(left, right, rel_tol=1.e-6, abs_tol=1.e-9):
        raise ValueError(f"Unmatched B26 error ({left} vs {right})")


def _trial(fit, reference, scores):
    starts = fit["starts"]
    if (len(starts) != BUDGET[0] or fit["penalty_weight"] != .008
            or fit["normalizer"] != reference["normalizer"]):
        raise ValueError("Changed B26 budget or travel penalty")
    for j, (row, old) in enumerate(zip(starts, reference["trials"], strict=True)):
        initial = row["initial_unit"]
        if (row["start"] != j or not 0 <= row["iterations"] <= BUDGET[1]
                or initial[0] != old["initial_unit"][0] or initial[1:] != starts[0]["initial_unit"][1:]):
            raise ValueError("Changed B26 exposure starts")
        _equal(row["loss"] + row["penalty_cost"], row["objective"])
    reset = dict(start=None, objective=fit["reset_loss"], best_unit=starts[0]["initial_unit"], loss=fit["reset_loss"])
    best = min([reset, *starts], key=lambda r: r["objective"])
    if fit["start"] != best["start"] or fit["unit"] != best["best_unit"]:
        raise ValueError("B26 selection did not use the training winner")
    _equal(best["loss"], fit["loss"])
    _equal(scores["fit"], fit["loss"])
    return dict(start=best["start"], objective=best["objective"], scores=scores,
                at_limit=sum(r["iterations"] == BUDGET[1] for r in starts))


def collect(bridge, support, groups, study):
    if (study["baseline"] != BASELINE or groups["baseline"] != BASELINE or groups["steps"] != BUDGET[1]
            or support["budget"] != BUDGET or study["budget"] != BUDGET
            or tuple(row["grade"] for row in support["grades"]) != GRADES or set(groups["grades"]) != set(GRADES)
            or tuple(row["grade"] for row in study["inputs"]) != GRADES):
        raise ValueError("Expected matched open grades, baseline and budget")
    a, b = (study["models"][key] for key in (BASELINE, ORIGINAL))
    if (a["code"] != "A02-1000" or b["variant"] != "original"
            or any(r["inputs"] != study["inputs"] or r["budget"] != BUDGET for r in (a, b))):
        raise ValueError("Changed native models or inputs")
    grades = {}
    for index, name in enumerate(GRADES):
        native = {"a02": a["grades"][index], "b25": b["grades"][index]}
        sup, group = support["grades"][index], groups["grades"][name]
        training, validation = study["inputs"][index], native["a02"]["inputs"]
        if (training["photo_count"] != 100 or training["mode"] != "xyz" or training["objective"] != "photo"
                or training["chart_sha256"] == validation["chart_sha256"] or group["design"] != b["design"]
                or any(training[k] != validation[k] for k in training if k not in ("chart_sha256", "grade_sha256"))
                or any(r["inputs"] != training or r["validation_inputs"] != validation or r["grade"] != name
                       for r in (sup, group))):
            raise ValueError("Mismatched B26 charts, grade or profile")
        for key, row in native.items():
            frozen = group["rows"][key]
            if (row["inputs"] != validation or row["grade"] != name or row["unit"] != frozen["unit"]
                    or row["normalizer"] != group["normalizer"] or row["start"] != sup["sensitivity"][0][key]):
                raise ValueError("Changed frozen winner")
            for split in SPLITS:
                _equal(row[split], frozen[split])
                if split != "fit":
                    _equal(row[split], sup[split]["total"][key])
        cells = []
        for i in CELLS:
            record = bridge[f"{i}-{name}"]
            if (record["cell"] != i or record["grade"] != name or record["inputs"] != training
                    or record["validation_inputs"] != validation
                    or record["design"] != _design(a["design"], b["design"], i)):
                raise ValueError(f"Unmatched B26 bridge cell {i} for {name}")
            cells.append(_trial(record["fit"], native["b25"], record["scores"]))
        splits = {key: factorial([r["scores"][key] for r in cells], native["a02"][key], native["b25"][key])
                  for key in SPLITS}
        grades[name] = dict(inputs=training, validation_inputs=validation, cells=cells, splits=splits)
    return dict(baseline=BASELINE, budget=BUDGET, grades=grades,
                designs=dict(a02=a["design"], b25=b["design"]), factors=FACTORS, reversions=REVERT)


def _triple(values):
    return " | ".join(f"{v:+.3f}" for v in values)


def _range(values):
    return f"{min(values):+.2f} to {max(values):+.2f}"


def summary(report):
    yield "# B26 open XYZ error attribution"
    yield ""
    yield ("All entries in the attribution tables are percentage points of native A02_1000 photo-weighted "
           "UCS MSE on that grade and split. Positive values raise error. Each cell refits its active Grade "
           "controls from the same four exposure starts for up to 200 steps. The lowest penalized training "
           "objective selects the fit. Reported MSE excludes the penalty. The 512 chart is independent.")
    yield ""
    yield ("The common domain uses B25 control ranges except for A02 Follow and its Grade shoulder where "
           "present. Cell 0 retains A02 mechanisms. Cell 15 uses B25 mechanisms. Both omit the extra "
           "response reserve term in native B25. The first and last rows of the decomposition account for "
           "the two endpoint refits, including optimizer sensitivity.")
    yield ""
    yield ("The four middle rows are Shapley values. Each averages the change from switching that mechanism "
           "to B25 across all 24 orders. T17 changes the Tone law. Landmarks changes the Tone, Toning and "
           "Black locations. Regional replaces Follow with Shadow and Highlight Saturation, including its "
           "independent landmarks. Remove shoulder drops A02 Grade compression. Node Output is absent throughout.")
    yield ""
    yield ("These are differences among finite-budget refits. Other controls can compensate, rankings can "
           "change with initialization and the two grades are not a population estimate. A large shoulder "
           "effect alone cannot establish that a scalar saturation curve would recover the gap.")
    yield ""
    yield "| Grade | Contribution | Train | Holdout | 512 |"
    yield "|---|---|---:|---:|---:|"
    grades = report["grades"]
    contributions = tuple(grades[GRADES[0]]["splits"]["fit"]["contributions"])
    for name in (*GRADES, "Mean"):
        members = grades.values() if name == "Mean" else [grades[name]]
        for label in (*contributions, "Total native gap"):
            values = []
            for split in SPLITS:
                parts = [g["splits"][split] for g in members]
                values.append(fmean(p["native_gap"] if label == "Total native gap" else p["contributions"][label]
                                    for p in parts))
            yield f"| {name} | {label} | {_triple(values)} |"
    for name, grade in grades.items():
        splits = [grade["splits"][s] for s in SPLITS]
        count = sum(r["at_limit"] for r in grade["cells"])
        yield ""
        yield "## " + name
        yield ""
        yield (f"{count} of {len(CELLS) * BUDGET[0]} starts reached the step limit. "
               "Each conditional effect switches one factor with the others held at their A02 settings "
               "(first), B25 settings (last) or all eight combinations (range).")
        yield ""
        yield "| Factor | Split | First | Last | Range |"
        yield "|---|---|---:|---:|---:|"
        for bit, factor in FACTORS.items():
            for split, result in zip(SPLITS, splits, strict=True):
                effects = result["conditional"][factor]
                yield (f"| {factor} | {split} | {effects['0']:+.3f} | {effects[str(15 ^ bit)]:+.3f} | "
                       f"{_range(effects.values())} |")
        yield ""
        yield ("Each interaction is the mean second difference across the four settings of the other "
               "two factors, followed by its range. A positive interaction means enabling one factor "
               "raises the marginal cost of the other. Shapley already includes these effects.")
        yield ""
        yield "| Pair | Train | Holdout | 512 |"
        yield "|---|---:|---:|---:|"
        for pair in splits[0]["pairwise"]:
            values = [r["pairwise"][pair].values() for r in splits]
            yield f"| {pair} | " + " | ".join(f"{fmean(v):+.2f} ({_range(v)})" for v in values) + " |"
        yield ""
        yield ("Cells 16–19 each restore a single A02 landmark group and refit everything else at cell 15. "
               "The following changes relative to cell 15 are separate diagnostics and need not add up.")
        yield ""
        yield "| Reversion | Train | Holdout | 512 |"
        yield "|---|---:|---:|---:|"
        for group in REVERT:
            yield f"| {group} | " + _triple(r["reversions"][group] for r in splits) + " |"
        yield ""
        yield "| Cell | B25 switches or reversion | Start | Train gap | Holdout gap | 512 gap |"
        yield "|---:|---|---:|---:|---:|---:|"
        for i, row in enumerate(grade["cells"]):
            title = (_label(i) or "None") if i < 16 else "Restore " + tuple(REVERT)[i - 16]
            gaps = _triple(r["cell_gaps"][i] for r in splits)
            yield f"| {i} | {title} | {row['start']} | {gaps} |"


def findings(result):
    """Separate direct measurements from hypotheses about optimizer behavior."""
    support = result["support"]["grades"][1]
    error = support["holdout"]["total"]
    parts = error["parts"]
    fits = {row["bits"]: row for row in result["domain"]["rows"]}
    transfer = result["transfer"]["rows"]
    costs = transfer["direct"]["penalty"]
    yield "# Why B25 lost the 8547 holdout"
    yield ""
    yield (f'B25 increased photo-weighted MSE by {error["percent"]:.2f}% on this split. '
           f'Chroma contributed {parts["chroma"]:+.2f} percentage points, hue {parts["hue"]:+.2f} '
           f'and lightness {parts["lightness"]:+.2f}. On the 512 chart the overall gap was '
           f'{support["validation"]["total"]["percent"]:+.2f}%. The tables below separate the changes '
           'in sampled colors and in errors on the same broad color groups.')
    yield ""
    yield ("Warp Exposure blends each sector's exposure stops with weight C² / (C² + (p J_A)²). "
           "Neutral Protection p sets the chroma-to-lightness ratio at half effect. Moving this "
           "control changes which colors get the exposure adjustment, including near-neutral colors. "
           "It also changes which Linear, Toning and Saturation edits the solver can use together.")
    yield ""
    yield (f'With A02 pixel math and positions unchanged, moving only Neutral Protection to the B25 '
           f'range and log coordinate takes holdout MSE from {fits[0]["scores"]["holdout"]:.4f} to '
           f'{fits[32]["scores"]["holdout"]:.4f}. Changing only the Warp Exposure span gives '
           f'{fits[16]["scores"]["holdout"]:.4f}. The translation check below tests representability '
           'independently of optimization.')
    yield ""
    yield (f'At the original B25 landmarks the transferred 8547 settings score '
           f'{transfer["direct"]["scores"]["holdout"]:.4f} on holdout. The additional response penalty '
           f'costs {costs["native"] - costs["travel_only"]:.4f} training MSE units at those settings. '
           f'Continuing from there with that penalty yields {transfer["native"]["scores"]["holdout"]:.4f}, '
           f'and with just base travel {transfer["travel_only"]["scores"]["holdout"]:.4f}. '
           'The current model can express the better result. The coordinate system, travel objective '
           'and optimization path matter. This diagnostic cannot establish a unique global optimum.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bridge", "study", "support", "groups", "support-summary", "groups-summary", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--analysis", nargs=3, action="append", required=True)
    args = parser.parse_args()
    bridge = {p.stem: json.loads(p.read_text()) for p in args.bridge.glob("*.json")}
    if set(bridge) != {f"{i}-{g}" for i in CELLS for g in GRADES}:
        raise ValueError("Expected exactly forty B26 bridge fits")
    report = collect(bridge, *(json.loads(path.read_text()) for path in (args.support, args.groups, args.study)))
    report.update(support=json.loads(args.support.read_text()), groups=json.loads(args.groups.read_text()))
    report.update({name: json.loads(Path(path).read_text()) for name, path, _ in args.analysis})
    if (report["transfer"]["inputs"] != report["grades"][GRADES[1]]["inputs"]
            or any(r["inputs"] != report["transfer"]["inputs"] for r in report["domain"]["rows"])):
        raise ValueError("Unmatched 8547 diagnostics")
    sections = ["\n".join(findings(report))]
    sections.extend(Path(path).read_text() for _, _, path in args.analysis)
    sections.append("\n".join(summary(report)))
    for path in (args.support_summary, args.groups_summary):
        body = path.read_text(encoding="utf-8")
        if not body.startswith("# B26 ") or not all("## " + g in body for g in GRADES):
            raise ValueError("Unexpected B26 summary")
        sections.append("\n".join(("#" if line.startswith("#") else "") + line for line in body.splitlines()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
