"""Select a Toning Shadows half-stop using only paired photographic holdout changes."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

from . import pg012_spec as spec


GRID = tuple(-16.5 + i / 2 for i in range(23))
MEAN_LIMIT, WORST_LIMIT = 2., 10.


def compare(losses, reference):
    if len(losses) != 9 or losses.keys() != reference.keys():
        raise ValueError("Expected the same nine grades")
    if not all(isfinite(x) and x > 0. for x in (*losses.values(), *reference.values())):
        raise ValueError("Expected positive finite losses")
    changes = {k: 100. * (losses[k] / reference[k] - 1.) for k in sorted(losses)}
    worst = max(changes, key=changes.get)
    return dict(mean=fmean(changes.values()), worst=changes[worst], worst_grade=worst, changes=changes)


def passes(result):
    # Equality is a pass, including the last bit of a floating-point ratio.
    return result["mean"] <= MEAN_LIMIT + 1.e-12 and result["worst"] <= WORST_LIMIT + 1.e-12


def select(screen, confirm, checks):
    """Resolve the earliest crossing, never a later return to the allowed range."""
    if set(screen) != set(range(len(GRID))) or not screen[0] or not confirm.get(0):
        raise ValueError("Incomplete screen or missing matched baseline")
    if not checks.keys() <= confirm.keys():
        raise ValueError("Only confirmed positions can be checked")
    full = confirm | checks
    last = len(GRID) - 1
    for i in range(1, last + 1):
        if not screen[i] and i not in full:
            raise ValueError(f"Unconfirmed screen failure at {GRID[i]} EV")
        if not full.get(i, True):
            if not full.get(i - 1):
                raise ValueError("Confirm the preceding half-stop")
            if i < last and i + 1 not in full:
                raise ValueError("Confirm the next half-stop to check for an isolated failure")
            if full.get(i + 1) and i not in checks:
                raise ValueError("Isolated failure requires a neighboring transfer")
            return dict(recommended=i - 1, first_failure=i)
    if last not in full:
        raise ValueError("Confirm the highest tested position")
    return dict(recommended=last, first_failure=None)


def load_group(folder, stage, index):
    rows = {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        p = row["provenance"]
        layout = p["design"]["layout"]
        steps, starts = (60, 2) if stage == "screen" else (500, 5)
        if stage == "check":
            starts += 2
        if (row["stage"] != stage or row["index"] != index or path.stem != row["grade"]
                or p["inputs"]["grade"] != row["grade"] or p["inputs"]["mode"] != row["mode"]
                or p["code"] != "PG 0.1.1" or p["design"]["space"] != "jmh"
                or layout[3] != spec.neutral(spec.REFERENCE * 2.**GRID[index])
                or row["pilot_steps"] != 12 or row["fit_steps"] != steps or len(row["fit"]["work"]) != starts
                or p["inputs"]["objective"] != "photo" or row["transfers"][0] != {"source": 0, "clipped": {}}):
            raise ValueError(f"Mismatched study record {path}")
        if stage == "check" and sorted(t["source"] for t in row["transfers"][1:]) != [index - 1, index + 1]:
            raise ValueError("Expected both adjacent confirmations")
        rows[row["grade"]] = row
    if Counter(r["mode"] for r in rows.values()) != {"xyz": 2, "aces": 7}:
        raise ValueError("Expected two Open XYZ and seven display fits")
    return rows


def summarize(index, rows, baseline):
    for grade, r in rows.items():
        b = baseline[grade]
        expected = dict(b["provenance"], design=r["provenance"]["design"])
        if (r["provenance"] != expected or r["validation"] != b["validation"]
                or r["seed_sha256"] != b["seed_sha256"]):
            raise ValueError(f"Unmatched model, view, seeds or charts for {grade}")
        x = r["provenance"]["design"]["layout"]
        y = b["provenance"]["design"]["layout"]
        if x[:3] + x[4:] != y[:3] + y[4:]:
            raise ValueError("Only Toning Shadows may change")
    s, low = next(iter(rows.values()))["provenance"]["design"]["layout"][3:5]
    result = dict(ev=GRID[index], nits=spec.REFERENCE * 2.**GRID[index], j=s,
                  gizmo_ratio=s / low, gizmo_gain=s / spec.neutral(spec.REFERENCE * 2.**GRID[0]))
    for split in ("holdout", "validation"):
        scores = {g: r["losses"][split]["mix"] for g, r in rows.items()}
        paired = compare(scores, {g: r["losses"][split]["mix"] for g, r in baseline.items()})
        groups = {}
        for mode in ("xyz", "aces"):
            keys = [g for g, r in rows.items() if r["mode"] == mode]
            groups[mode] = dict(loss=fmean(scores[g] for g in keys), change=fmean(paired["changes"][g] for g in keys))
        coverage = {k: fmean(r["coverage"][split][k] for r in rows.values()) for k in ("fade", "fall", "above")}
        result[split] = dict(paired, groups=groups, coverage=coverage, loss=scores)
    result["passed"] = passes(result["holdout"])
    hits = [k for r in rows.values() for k in r["hits"]]
    result["hits"] = dict(grade=sum(k in spec.GRADE_NAMES for k in hits), output=sum(k in spec.OUTPUT_NAMES for k in hits))
    result["inverse"] = {}
    for chart in ("primary", "validation"):
        probes = [r["inverse"][chart] for r in rows.values()]
        result["inverse"][chart] = dict(error=max(p["error"] for p in probes),
                                       failures=sum(p["failures"] for p in probes),
                                       supported_failures=sum(p["supported_failures"] for p in probes))
    result["fits"] = {g: {k: r[k] for k in ("mode", "controls", "losses", "coverage", "inverse", "hits",
                                           "transfers", "fit", "pilot_steps", "fit_steps")} for g, r in rows.items()}
    return result


def study(batches, screening):
    records = {"screen": {}, "confirm": {}, "check": {}}
    for stage, number, path in batches:
        i = int(number)
        if i in records[stage] or i not in range(len(GRID)):
            raise ValueError("Repeated or unknown half-stop")
        records[stage][i] = load_group(Path(path), stage, i)
    base = records["screen"][0]
    if set(records["screen"]) != set(range(len(GRID))):
        raise ValueError("Missing half-stop in the screen")
    if not screening:
        summarize(0, records["confirm"][0], base)  # Check matched input provenance across budgets.
    data = {}
    for stage, groups in records.items():
        data[stage] = {i: summarize(i, rows, records["screen" if stage == "screen" else "confirm"][0])
                       for i, rows in sorted(groups.items())}
    status = [{i: r["passed"] for i, r in data[k].items()} for k in records]
    decision = None if screening else select(*status)
    first = next((i for i, ok in status[0].items() if not ok), None)
    return dict(format="pg011-toning-shadows-v1", ev=GRID, first_screen_failure=first, decision=decision,
                limits_percent=dict(mean=MEAN_LIMIT, worst=WORST_LIMIT),
                seed_sha256=next(iter(base.values()))["seed_sha256"],
                inputs={g: dict(provenance=r["provenance"], validation=r["validation"]) for g, r in base.items()},
                **data)


def markdown(data):
    lines = ["# PG 0.1.1 Toning Shadows", "",
             "Each half-stop moves only the first Toning landmark relative to 203 nits. "
             "Low Midtones stays at −5 EV. Both budgets refit all 60 Grade controls and, for display grades, "
             "three AP1 Output controls before OpenDRT v1.1.0.", "",
             "Each grade contributes one relative change in photographic 256 holdout loss versus its own "
             "−16.5 EV fit at the same budget. The first confirmed mean above +2% or single grade above +10% "
             "ends the search. The independent 512 chart is diagnostic.", ""]
    first = data["first_screen_failure"]
    lines.append("All screened positions passed." if first is None else f"The screen first failed at {GRID[first]} EV.")
    decision = data["decision"]
    if decision:
        full = data["confirm"] | data["check"]
        pick, fail = decision["recommended"], decision["first_failure"]
        labels = list(dict.fromkeys([0, pick] + ([] if fail is None else [fail])))
        outcome = ("Highest tested position." if fail is None else f"First confirmed failure at {GRID[fail]} EV.")
        lines += ["", f"**Recommended landmark {GRID[pick]} EV**. {outcome}", "",
                  "| EV | Nits | J | Drag vs Low Midtones | Mean Δ | Worst Δ | Fade | Fall |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for i in labels:
            row = full[i]
            h = row["holdout"]
            lines.append(f"| {row['ev']} | {row['nits']:.6f} | {row['j']:.5f} | {row['gizmo_ratio']:.2%} | "
                         f"{h['mean']:+.3f}% | {h['worst']:+.3f}% | {h['coverage']['fade']:.5%} | "
                         f"{h['coverage']['fall']:.3%} |")
        lines += ["", f"At {GRID[pick]} EV the same unclipped Gizmo drag produces "
                  f"{full[pick]['gizmo_gain']:.2f}× the PG 0.1.1 Shadows tint offset. "
                  "Fade and Fall show average photographic holdout mass at |J| up to Shadows and between "
                  "Shadows and Low Midtones, measured immediately before Toning.", "",
                  "## Matched confirmation by grade", "",
                  "| Grade | " + " | ".join(f"{GRID[i]} EV loss | Δ" for i in labels) + " |",
                  "|---|" + "---:|---:|" * len(labels)]
        for grade in full[0]["fits"]:
            scores = [full[i]["holdout"] for i in labels]
            lines.append(f"| {grade} | " + " | ".join(
                f"{h['loss'][grade]:.7f} | {h['changes'][grade]:+.3f}%" for h in scores) + " |")
        if fail is not None:
            grade = full[fail]["holdout"]["worst_grade"]
            lines += ["", f"### Largest increase at the crossing · {grade}", "",
                      "| EV | Black Level J | Fade | Fall | 256 holdout Δ | 512 validation Δ |",
                      "|---:|---:|---:|---:|---:|---:|"]
            for i in labels:
                r = full[i]
                fit = r["fits"][grade]
                weights = fit["coverage"]["holdout"]
                lines.append(f"| {r['ev']} | {fit['controls']['merged_black_level']:.4f} | "
                             f"{weights['fade']:.3%} | {weights['fall']:.3%} | "
                             f"{r['holdout']['changes'][grade]:+.3f}% | {r['validation']['changes'][grade]:+.3f}% |")
    lines += ["", "The short screen uses one neutral start and a compensated transfer. Confirmation uses "
              "four fresh starts and that same transfer. All starts receive 12 pilot steps then up to 60 "
              "or 500 main steps. Selection within a fit uses its training objective.", ""]
    for key, title in (("screen", "Short screen"), ("confirm", "Confirmation"), ("check", "Neighbor checks")):
        if not data[key]:
            continue
        lines += [f"## {title}", "",
                  "| EV | Mean Δ | Worst Δ | Worst grade | XYZ 512 | Display 512 | Grade / Output hits | "
                  "Max inverse | Misses total / weighted | Result |",
                  "|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"]
        for row in data[key].values():
            h, v, hits = row["holdout"], row["validation"]["groups"], row["hits"]
            inv = row["inverse"].values()
            worst = h["worst_grade"] if row["ev"] != GRID[0] else "—"
            lines.append(f"| {row['ev']} | {h['mean']:+.3f}% | {h['worst']:+.3f}% | {worst} | "
                         f"{v['xyz']['loss']:.7f} ({v['xyz']['change']:+.2f}%) | "
                         f"{v['aces']['loss']:.7f} ({v['aces']['change']:+.2f}%) | "
                         f"{hits['grade']} / {hits['output']} | {max(x['error'] for x in inv):.3g} | "
                         f"{sum(x['failures'] for x in inv)} / {sum(x['supported_failures'] for x in inv)} | "
                         f"{'Pass' if row['passed'] else 'Fail'} |")
        lines.append("")
    lines += ["The 512 columns show group mean loss and mean per-grade relative change. Hits count nondefault "
              "sliders within one millionth of their span of a limit, including ordered Tone and Warp gaps. "
              "Inverse checks cover every chart pixel in open AP1, including zero-weight colors. A miss exceeds "
              "2 × 10⁻⁸ absolute channel error divided by one plus the absolute source value. The second "
              "count includes only pixels with positive photographic weight.", "",
              "The companion JSON includes every per-grade change, fitted control, coverage fraction, "
              "inverse diagnostic, input hash and optimizer summary.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", nargs=3, action="append", required=True)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    result = study(args.batch, args.screen_only)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text(markdown(result))
