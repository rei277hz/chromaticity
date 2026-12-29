"""Compare frozen open XYZ designs against one common reference."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from .b26_attribution import BASELINE, ORIGINAL, GRADES, BUDGET


SPLITS = ("holdout", "validation")
COLUMNS = ("fit", *SPLITS, "uniform_fit", "uniform_holdout", "uniform_validation")


def measure(row, reference):
    if row["inputs"] != reference["inputs"] or tuple(row["grades"]) != GRADES:
        raise ValueError("Changed 256 chart, profile or grade order")
    deltas = {}
    for grade in GRADES:
        result, base = row["grades"][grade], reference["grades"][grade]
        if (result["inputs"] != base["inputs"] or result["normalizer"] != base["normalizer"]
                or result["grade"] != grade or result["mode"] != "xyz"):
            raise ValueError("Changed 512 replay or penalty normalization")
        if any(not 0. < base[key] < math.inf or not 0. <= result[key] < math.inf for key in COLUMNS):
            raise ValueError("Invalid replay scores")
        deltas[grade] = {key: 100. * (result[key] / base[key] - 1.) for key in COLUMNS}
    gaps = [d[split] for d in deltas.values() for split in SPLITS]
    return dict(row, delta=deltas, worst=max(gaps), mean=fmean(gaps), wins=sum(g < 0. for g in gaps))


def rank(row):
    return row["worst"], row["mean"], row["count"], row["name"]


def select(references, candidates):
    if [r["name"] for r in references] != [BASELINE, ORIGINAL]:
        raise ValueError("Missing A02 or B25 reference")
    baseline = references[0]
    rows = [measure(r, baseline) for r in references]
    skipped, evaluated = [], []
    for candidate in candidates:
        selection = candidate["placement"]
        if candidate.get("skipped"):
            if selection["next"] or not selection["blocked"]:
                raise ValueError("Missing results for eligible layout")
            skipped.append(selection)
            continue
        entry, = selection["next"]
        if (selection["blocked"] or candidate["budget"] != BUDGET or candidate["name"] != entry["label"]
                or candidate["design"] != dict(entry["design"], law=selection["variant"])
                or candidate["inputs"] != entry["inputs"]):
            raise ValueError("Changed placement or budget")
        row = measure(candidate, baseline)
        audit = row["audit"]
        failures = list(audit["failures"])
        if row["count"] > 63:
            failures.append("Grade control budget")
        if audit["roundtrip_failures"] or audit["grade_endpoints"] or audit["grade_blocked"]:
            if not failures:
                raise ValueError("Missing control or inverse failure")
        row.update(failures=failures, eligible=not failures)
        evaluated.append(row)
    if len({r["name"] for r in evaluated}) != len(evaluated):
        raise ValueError("Duplicate B26 candidate")
    evaluated.sort(key=rank)
    qualified = [r for r in evaluated if r["eligible"] and r["wins"] == 4]
    winner = qualified[0] if qualified else None
    return dict(baseline=BASELINE, budget=BUDGET, models=rows + evaluated, skipped=skipped,
                winner=winner["name"] if winner else None, next=winner["placement"]["next"] if winner else [])


def summary(study):
    yield "# B26 open XYZ search"
    yield ""
    if study["winner"]:
        yield f'**{study["winner"]} beats {BASELINE} on both grades and both charts and passes the usability checks.**'
    else:
        yield "**No candidate cleared all four accuracy checks and the usability checks.**"
    yield ""
    yield ("The metric is photographic-weighted UCS MSE with the tracked 100-scene profile. "
           "Negative percentages mean lower MSE than A02_1000. Each candidate has one continuous layout shared by "
           "both grades. Each grade has its own settings. No score includes Node Output or a travel cost.")
    yield ""
    yield ("Four joint placements use up to 100 steps each on the two XYZ training sets, initialized from B22 "
           "pilots. The prior nine-grade continuous layout supplies two of the starting layouts. "
           "If any start reaches a search limit, all four repeat with expanded bounds. Unresolved contacts "
           "block the design. Curvature is softly penalized above 12.5 and must be at most 15 for selection. "
           "A retry targets 11 if no start passed. Among feasible starts, placement uses only the training "
           "objective including the geometry costs. Soft costs favor a shadow plateau of at least 0.04 "
           "and keep the first and last Toning anchors below White away from black and White by 2 and 5 J_A.")
    yield ""
    yield ("All Grade fits start at reset with exposure offsets 0, +0.25, −0.35 and +0.5 EV and take at most "
           "200 steps each. Training MSE plus the original 0.008 normalized travel cost selects the settings. "
           "The holdout and independent 512 chart rank complete designs by worst gap, then mean gap, then "
           "fewer controls. Both charts have informed design exploration, so neither estimates performance on "
           "unseen designs or other film stocks.")
    yield ""
    yield "| Design | Grade sliders | 5219 holdout | 5219 512 | 8547 holdout | 8547 512 | Mean | Checks |"
    yield "|---|---:|---:|---:|---:|---:|---:|---|"
    for i, row in enumerate(study["models"]):
        status = ("Reference" if i < 2 else "Winner" if row["name"] == study["winner"] else
                  "Pass" if row["eligible"] else "Excluded")
        values = " | ".join(f'{d[k]:+.3f}%' for d in row["delta"].values() for k in SPLITS)
        yield f'| {row["name"]} | {row["count"]} | {values} | {row["mean"]:+.3f}% | {status} |'
    yield ""
    yield "## Design changes"
    yield ""
    yield ("Original re-places continuous B25 for Open XYZ. Exposure restores the A02 Warp Exposure span. "
           "Linear and precision change only the solver coordinate for Warp Neutral Protection. Linear interpolates "
           "its physical value, precision squares the unit coordinate before the B25 log mapping. Both keep "
           "the same physical range and reset. The travel cost uses these coordinates. Adaptive and geometric "
           "change T17 tangents with the same controls.")
    yield ""
    yield ("Absolute adds signed Vivid Softness above a saturation of 0.1. Its strength follows excess chroma. "
           "Relative scales excess by absolute lightness. Knee makes the onset adjustable. Root uses an "
           "unbounded square-root tail. The other tapers retain a linear tail. Adaptive-taper combines adaptive "
           "tangents with the absolute taper. These are algebraically reversible Grade operations. The three "
           "B22 Output controls stay separate.")
    yield ""
    yield "## Checks and exclusions"
    yield ""
    yield ("The audit tests neutral reset, positive Tone tangents and secants, Warp certificates and signed "
           "round trips on both full charts. No nondefault Grade endpoint or blocked slider is allowed. "
           "New saturation controls need measurable response and at least 5% physical and effective travel "
           "each way on both weighted charts. Regional shape refers to the isolated guides before any "
           "additional global taper. Near counts are descriptive.")
    yield ""
    yield "| Design | Inverse failures | Endpoints | Blocked | Near | Peak regional curvature | Exclusion |"
    yield "|---|---:|---:|---:|---:|---:|---|"
    for row in study["models"][2:]:
        a = row["audit"]
        yield (f'| {row["name"]} | {a["roundtrip_failures"]} | {a["grade_endpoints"]} | {a["grade_blocked"]} | '
               f'{a["grade_near"]} | {a["regional"]["peak_curvature"]:.3f} | {", ".join(row["failures"]) or "—"} |')
    for item in study["skipped"]:
        reasons = sorted({key for r in item["blocked"].values() for key in (r if isinstance(r, dict) else [r])})
        yield f'| B26 {item["variant"]} | — | — | — | — | — | Placement rejected for {", ".join(reasons)} |'
    yield ""
    yield "## Raw scores"
    for name in GRADES:
        yield ""
        yield f"### {name}"
        yield ""
        yield "| Design | Start | Train | Holdout | 512 | Uniform train | Uniform holdout | Uniform 512 |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|"
        for row in study["models"]:
            grade = row["grades"][name]
            values = " | ".join(f"{grade[k]:.6f}" for k in COLUMNS)
            yield f'| {row["name"]} | {grade["start"]} | {values} |'
    if study["winner"]:
        winner, = (r for r in study["models"] if r["name"] == study["winner"])
        yield ""
        yield "## Selected design"
        yield ""
        layout = winner["design"]
        positions = layout["locations"]
        def coords(indices):
            return ", ".join(f"{positions[i]:.8f}" for i in indices)
        yield f'- Tone destinations in J_A are {coords((0, 1, 7))}.'
        yield f'- Toning positions in J_A are {coords((2, 3, 4, 8))}.'
        yield f'- Black Level ends at {positions[6]:.8f} J_A. The Saturation Contrast pivot is {positions[10]:.8f}.'
        heights = ", ".join(f"{x:.8f}" for x in layout["saturation"][:-1])
        yield f'- Regional Saturation heights are {heights}. Its peak is {layout["regional_peak"]:.8f} J_A.'
        yield ""
        yield "### Sensitivity to the four starts"
        yield ""
        yield ("The lowest objective in each grade determines its single reported result. "
               "A star marks the selected start. The costs below are in training MSE units.")
        yield ""
        yield "| Grade | Start | Iterations | Train | Cost | Objective | Holdout | 512 |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|"
        for name, row in winner["grades"].items():
            for t in row["trials"]:
                star = " ★" if row["start"] == t["start"] else ""
                yield (f'| {name} | {t["start"]}{star} | {t["iterations"]} | {t["loss"]:.5f} | '
                       f'{t["penalty_cost"]:.5f} | {t["objective"]:.5f} | {t["holdout"]:.5f} | {t["validation"]:.5f} |')
        yield ""
        yield "### Controls close to a limit"
        yield ""
        for row in winner["audit"]["grades"]:
            near = [f'{k} at {v["value"]:.6g} ({100. * min(v["room"]):.2f}% left)'
                    for k, v in row["travel"].items() if v["status"] == "near"]
            yield f'- {row["grade"]} has ' + (", ".join(near) if near else "no controls within 5% of a limit") + "."


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--score", action="append", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    report = select(json.loads(args.references.read_text()), [json.loads(s.read_text()) for s in args.score])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n".join(summary(report)) + "\n")


if __name__ == "__main__":
    main()
