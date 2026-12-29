"""Summarize frozen PG 0.1 Linear trials. No fitting or winner selection here."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np

from . import linear, pg01_linear, pg01_matrix as matrix


GATE = .05
METRICS = ("fit", "holdout", "validation")
LABELS = {
    "xy": "Previous xy",
    "slider": "Previous 75% solver",
    "matched_slider": "75% with shared penalty scale",
    "no_linear_penalty": "75% without Linear penalty",
    "free": "Direct matrix",
    "standard": "Exported PG 0.1",
    "current": "Current range refit",
    "wide": "Wider range refit",
}


def geometry(values):
    """Express the same output rays in xy with full-primary references."""
    v = np.asarray(values).copy()
    v[:3] = linear.DEFAULTS[:3]
    directional = matrix.matrix_from_values(v)
    result = {}
    for name, (anchor, _) in zip(("red", "blue"), pg01_linear.AXES, strict=True):
        target = directional @ anchor
        if target.sum() <= 0.:
            result[name] = dict(reachable=False, reason="nonpositive_xyz_sum")
            continue
        xy = target[:2] / target.sum()
        reference = np.asarray(anchor)[:2] / sum(anchor)
        ratio = complex(*(xy - linear.WHITE_XY)) / complex(*(reference - linear.WHITE_XY))
        spread = 100. * (abs(ratio) - 1.)
        reason = "xy_floor" if xy[1] < .01 else "spread" if spread > 150. + 1.e-8 else None
        result[name] = dict(reachable=reason is None, reason=reason, xy=xy.tolist(),
                            heading=float(np.angle(ratio, deg=True)), spread=spread)
    return result


def travel(info):
    """Report usable distance in native units, including the edges of the white polygon."""
    values = info["values"]
    if values is None:
        return None
    low, high = np.array(matrix.PRODUCT)
    for i in (1, 2):
        for a, b, c in pg01_linear.WHITE_PLANES:
            slope = (a, b)[i - 1]
            if slope:
                bound = -(c + (b, a)[i - 1] * values[3 - i]) / slope
                if slope > 0:
                    low[i] = max(low[i], bound)
                else:
                    high[i] = min(high[i], bound)
    return {name: [float(value - low[i]), float(high[i] - value)] if i < 7 else "circular"
            for i, (name, value) in enumerate(zip(linear.NAMES, values))}


def change(trials, narrow, broad):
    a, b = trials[narrow]["losses"], trials[broad]["losses"]
    return {k: b[k] / a[k] - 1. for k in METRICS}


def passes(delta):
    return all(delta[k] <= -GATE + 1.e-12 for k in ("holdout", "validation"))


def evidence(trials):
    first = change(trials, "current", "wide")
    result = dict(first=first, repeat=None, single={}, flagged=False, controls=[])
    if "wide_repeat" not in trials:
        return result
    repeat = change(trials, "current_repeat", "wide_repeat")
    single = {k[5:]: change(trials, "current_repeat", k) for k in trials if k.startswith("only_")}
    crossed = set(trials["wide"]["decomposition"]["violations"])
    crossed.intersection_update(trials["wide_repeat"]["decomposition"]["violations"])
    flagged = bool(crossed) and passes(first) and passes(repeat)
    controls = sorted(k for k in crossed if flagged and k in single and passes(single[k]))
    result.update(repeat=repeat, single=single, flagged=flagged, controls=controls)
    return result


def summarize(data):
    trials = data["trials"]
    standard = trials["standard"]["decomposition"]
    if not standard["reachable"]:
        raise ValueError("An exported matrix cannot be reconstructed")
    free = trials["free"]["decomposition"]
    work = data["fallback"]["work"] if data["fallback"] else []
    return dict(steps=data["steps"], losses={k: row["losses"] for k, row in trials.items()},
                free=free, standard=standard, wide=trials["wide"]["decomposition"],
                travel=travel(standard), xy_full_reference=geometry(standard["values"]),
                fallback=data["fallback"] is not None, range_test=evidence(trials),
                evaluations={key: sum(v["evaluations"] for v in rows) for key, rows in (
                    ("pilot", data["pilot_work"]), ("main", data["direct_work"]), ("fallback", work))})


def report(records):
    if (len({r["grade"] for r in records}) != 9 or len(records) != 9
            or sum(r["mode"] == "xyz" for r in records) != 2
            or len({r["inputs"]["weights_sha256"] for r in records}) != 1):
        raise ValueError("Expected nine distinct matched grades with a single photo profile")
    cases = []
    for record in records:
        if [data["steps"] for data in record["budgets"]] != [25, 100]:
            raise ValueError("Missing or unsorted trial budgets")
        rows = [summarize(d) for d in record["budgets"]]
        flagged = rows[-1]["range_test"]["flagged"]
        examples = []
        if flagged:
            trials = record["budgets"][-1]["trials"]
            for key in ("current_repeat", "wide_repeat"):
                examples.append(dict(label=key, theta=trials[key]["theta"], matrix=trials[key]["matrix"]))
        cases.append(dict(grade=record["grade"], mode=record["mode"], budgets=rows,
                          flagged=flagged, examples=examples))
    summary = []
    for i, steps in enumerate((25, 100)):
        for mode in ("xyz", "aces", "all"):
            rows = [c["budgets"][i] for c in cases if c["mode"] == mode or mode == "all"]
            scores = {key: {m: mean(row["losses"][key][m] for row in rows) for m in METRICS} for key in LABELS}
            summary.append(dict(steps=steps, mode=mode, count=len(rows), losses=scores,
                                fallback=sum(r["fallback"] for r in rows),
                                evaluations={k: sum(r["evaluations"][k] for r in rows)
                                             for k in ("pilot", "main", "fallback")}))
    return dict(threshold=GATE, controls=list(linear.NAMES), summary=summary, cases=cases)


def markdown(data):
    lines = ["# PG 0.1 Linear range study", "",
             "Lower numbers indicate lower photo-weighted mean squared modCAM16-UCS error. "
             "Two open XYZ and seven AP1/OpenDRT display grades have equal weight in the overall mean.", "",
             "The default fit starts in matrix coordinates. A constrained refit runs only when recovery fails. "
             "The range comparison also refits both domains from matched physical seeds. Its additional "
             "iterations are excluded from default solver costs.", ""]
    for i, steps in enumerate((25, 100)):
        group = next(a for a in data["summary"] if a["steps"] == steps and a["mode"] == "all")
        lines.extend([f"## {steps} main steps", "", "| Method | Fit | Holdout | Validation |",
                      "|---|---:|---:|---:|"])
        for key, title in LABELS.items():
            lines.append("| " + title + " | " + " | ".join(f"{group['losses'][key][s]:.5f}" for s in METRICS) + " |")
        work = group["evaluations"]
        lines.extend(["", f"Of nine grades, {group['fallback']} required constrained recovery. "
                      f"The pilots used {work['pilot']} full gradient evaluations, the main fits used "
                      f"{work['main']} and the constrained refits added {work['fallback']}.", "",
                      "| Grade | Standard fit | Holdout | Validation | Free matrix exceptions | "
                      "Wider holdout | Wider validation |",
                      "|---|---:|---:|---:|---|---:|---:|"])
        for case in data["cases"]:
            row = case["budgets"][i]
            delta = row["range_test"]["first"]
            values = " | ".join(f"{row['losses']['standard'][s]:.4f}" for s in METRICS)
            free = row["free"]
            issues = ", ".join(free["reasons"] + free["violations"]) or "None"
            lines.append(f"| {case['grade']} | {values} | {issues} | {delta['holdout']:+.2%} | "
                         f"{delta['validation']:+.2%} |")
    lines.extend(["", "## Range evidence", "",
                  "Wider percentages compare the paired refits. Negative values favor wider controls. "
                  "A flag requires at least 5% lower holdout and validation errors at 100 steps and "
                  "on the cross-seeded repeat, with a common exceeded control. An individual recommendation "
                  "also requires the same improvement when only that control expands.", ""])
    flagged = [case for case in data["cases"] if case["flagged"]]
    for case in flagged:
        controls = case["budgets"][-1]["range_test"]["controls"]
        lines.append(f"- {case['grade']} — " + (", ".join(controls) if controls else "combined change only"))
    if not flagged:
        lines.append("No wider range met the repeatability threshold.")
    lines.extend(["", "The report JSON includes each matrix decomposition, travel, range diagnostics and "
                  "full-primary xy equivalents. The trials directory contains all frozen candidates and inputs. "
                  "Headings are circular. Negative travel denotes a control outside its production range.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = report([json.loads(p.read_text()) for p in sorted(args.trials.glob("*.json"))])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
