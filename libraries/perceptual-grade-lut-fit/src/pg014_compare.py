"""Report the standard nine-grade fits under identical charts, views and budgets."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import pg013_spec, pg014_spec


SPECS = (pg013_spec, pg014_spec)
SPLITS = ("train", "holdout", "validation", "uniform_validation")
MATCH = ("inputs", "design", "calibration", "black_start", "toe_law", "cone_sha256", "density_range",
         "linear_references", "solver", "linear_units", "linear_travel_penalty", "view", "metrics",
         "ungraded_mse", "travel_weight", "pilot_steps")


def endpoints(spec, settings):
    hits = []
    for name, value in settings.items():
        lo, hi = spec.LIMITS[name]
        if not lo - 1.e-9 <= value <= hi + 1.e-9:
            raise ValueError(f"Out of range {name}")
        if min(value - lo, hi - value) <= 1.e-6 * (hi - lo):
            default = " (reset)" if abs(value - spec.DEFAULTS[name]) <= 1.e-9 else ""
            hits.append(f"{name}={value:g}{default}")
    return hits


def read(spec, fits, scores):
    rows = {}
    for path in sorted(scores.glob("*.json")):
        score = json.loads(path.read_bytes())
        raw = (fits / path.name).read_bytes()
        fit = json.loads(raw)
        stamp = score["provenance"]
        controls = score["controls"]
        mode = stamp["inputs"]["mode"]
        if (stamp["code"] != spec.MODEL or stamp != fit["provenance"] or controls != fit["controls"]
                or sha256(raw).hexdigest() != score["fit_sha256"] or stamp["inputs"]["grade"] != path.stem
                or set(controls["grade"]) != set(spec.GRADE_NAMES)
                or (set(controls["output"] or {}) != set(spec.OUTPUT_NAMES) if mode == "aces"
                    else controls["output"] is not None)
                or (fit["pilot_steps"], len(fit["pilot"]["work"]), len(fit["fit"]["work"])) != (12, 2, 2)):
            raise ValueError(f"Mismatched {spec.MODEL} score for {path.name}")
        rows[path.stem] = dict(mode=mode, steps=fit["fit_steps"], score=score,
                               grade_hits=endpoints(spec, controls["grade"]),
                               output_hits=endpoints(spec, controls["output"] or {}))
    if sorted(row["mode"] for row in rows.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected seven display and two open grades")
    return rows


def summary(rows):
    rows = list(rows)
    losses = {key: fmean(r["score"]["losses"][key]["mix"] for r in rows) for key in SPLITS}
    probes = [probe for r in rows for probe in r["score"]["inverse"].values()]
    return dict(**losses, misses=sum(p["failures"] for p in probes), samples=sum(p["samples"] for p in probes),
                supported_misses=sum(p["supported_failures"] for p in probes), worst=max(p["error"] for p in probes),
                grade_hits=sum(len(r["grade_hits"]) for r in rows), output_hits=sum(len(r["output_hits"]) for r in rows))


def compare(old, new):
    if old.keys() != new.keys() or len({v["steps"] for rows in (old, new) for v in rows.values()}) != 1:
        raise ValueError("Mismatched grades or fit budgets")
    for grade in old:
        a, b = old[grade]["score"], new[grade]["score"]
        if a["validation"] != b["validation"] or any(a["provenance"][k] != b["provenance"][k] for k in MATCH):
            raise ValueError(f"Changed landmarks, calibration or scoring inputs for {grade}")
        if old[grade]["mode"] == "xyz" and any(
                not math.isclose(a["losses"][k]["mix"], b["losses"][k]["mix"], rel_tol=1.e-9) for k in SPLITS):
            raise ValueError(f"Open Grade changed for {grade}")
    groups = {"Open XYZ": "xyz", "AP1 with OpenDRT": "aces", "All": None}
    models = {pg013_spec.MODEL: old, pg014_spec.MODEL: new}
    averages = {label: {model: summary(row for row in rows.values() if mode is None or row["mode"] == mode)
                        for model, rows in models.items()} for label, mode in groups.items()}
    return dict(steps=next(iter(old.values()))["steps"], averages=averages, models=models,
                probes=probe_misses(models))


def probe_misses(models):
    """Separate changes in fitted Grade settings from changes in the open implementation."""
    import numpy as np
    from . import pg013_reference, pg014_reference

    checks = []
    for version, rows in models.items():
        for name, row in rows.items():
            score = row["score"]
            for split, probe in score["inverse"].items():
                if not probe["failures"]:
                    continue
                settings = score["controls"]["grade"]
                source = np.array([probe["source"]])
                errors = []
                for ref in (pg013_reference, pg014_reference):
                    opened = ref.evaluate_ap1(source, settings)
                    restored = ref.evaluate_ap1(opened, settings, inverse=True)
                    errors.append(float(np.max(abs(restored-source) / (1. + abs(source)))))
                checks.append(dict(version=version, name=name, split=split, index=probe["index"],
                                   errors=errors, supported=probe["supported_failures"], worst=probe["error"]))
    return checks


def markdown(data):
    lines = ["# PG 0.1.4 and PG 0.1.3 · nine-grade comparison", "",
             f"Two starts per grade, 12 pilot steps and {data['steps']} main steps. "
             "Both models use the same fixed landmarks and 100-scene profile. "
             "Display fits use AP1 Output and OpenDRT v1.1.0. Open XYZ skips Output.", "",
             "Scores average three normalized squared color errors. Lower is better. "
             "The 256 chart supplies training and holdout. The independent 512 chart supplies validation. "
             "All columns use photographic weights except Uniform. Each grade has equal weight in group means.", "",
             "| Group | Model | Train | Holdout | Validation | Uniform | Inverse misses | Grade endpoints | Output endpoints |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, pair in data["averages"].items():
        for model, row in pair.items():
            losses = " | ".join(f"{row[k]:.7f}" for k in SPLITS)
            lines.append(f"| {group} | {model} | {losses} | {row['misses']} / {row['samples']} | "
                         f"{row['grade_hits']} | {row['output_hits']} |")
    lines.extend(["", "## Per-grade errors", "", "Each pair lists PG 0.1.3 then PG 0.1.4. "
                  "The change is relative to PG 0.1.3 photographic validation. Inverse misses count all open "
                  "round trips above 2 × 10⁻⁸ normalized AP1 error across both charts, including zero-weight colors.", "",
                  "| Grade | Train | Holdout | Validation | Change | Uniform | Inverse misses |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    old, new = data["models"].values()
    for name in sorted(old, key=lambda n: (old[n]["mode"] != "xyz", n)):
        a, b = (summary([rows[name]]) for rows in (old, new))
        cells = [f"{a[k]:.7f} / {b[k]:.7f}" for k in SPLITS]
        cells.insert(3, f"{b['validation']/a['validation']-1.:+.2%}")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {a['misses']} / {b['misses']} |")
    if data["probes"]:
        lines.extend(["", "### Open inverse diagnostics", "",
                      "For each affected grade and split, replay the worst input with the same fitted open "
                      "controls in both public evaluators. The chart check uses a single compiled forward and "
                      "inverse pass. Public replay stores the intermediate AP1 color.", ""])
        for probe in data["probes"]:
            e, f = probe["errors"]
            lines.append(f"- {probe['version']} {probe['name']} {probe['split']} pixel {probe['index']} had "
                         f"error {probe['worst']:.6g}. Public replay gives {e:.6g} in PG 0.1.3 and {f:.6g} in "
                         f"PG 0.1.4. {probe['supported']} misses in this split had positive photographic weight.")
    lines.extend(["", "## Fitted Output and endpoints", "",
                  "Endpoint counts include reset positions within one millionth of a slider's range. "
                  "The endpoint columns list every such setting, including open Grade controls. "
                  "The slider values below are fits to the display targets. Product defaults are set separately.", ""])
    for spec, rows, header in ((pg013_spec, old, "Strength | Knee"), (pg014_spec, new, "Protection | Compression Reach")):
        lines.extend([f"### {spec.MODEL}", "", f"| Grade | {header} | Density | Endpoints |",
                      "|---|---:|---:|---:|---|"])
        for name, row in rows.items():
            output = row["score"]["controls"]["output"]
            values = " | ".join(f"{output[k]:.6f}" for k in spec.OUTPUT_NAMES) if output else "— | — | —"
            ends = ", ".join(row["grade_hits"] + row["output_hits"]) or "—"
            lines.append(f"| {name} | {values} | {ends} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = compare(*(read(spec, *pair) for spec, pair in zip(SPECS, args.pair, strict=True)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
