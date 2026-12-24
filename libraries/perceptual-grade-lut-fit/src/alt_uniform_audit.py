"""Replay all photo-selected control winners with equal mass per eligible chart pixel."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_dataset, alt_model as model, alt_select, chart_weights, control_report, control_scores
from . import optimizer, xyz


REFERENCE = model.BASELINE.key
PARTS = control_scores.PARTS
FIELDS = ("loss", "mean_delta_e", "p95_delta_e")


def _digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def domain(source, weights, target, grade, path):
    """Preserve the exact display mask even for pixels with zero photo mass."""
    saved = path / "included.npy"
    if target["mode"] == "aces":
        keep = alt_dataset.rec709_mask(grade)
        mask = np.load(saved, allow_pickle=False)
        if (mask.dtype != bool or mask.shape != (source.size, source.size)
                or not np.array_equal(mask.ravel(), keep)):
            raise ValueError("Saved mask differs from the graded linear Rec.709 cube")
        weights, summary = alt_dataset.restrict(source, weights, grade)
        if target["filter"] != summary:
            raise ValueError("Mismatched display filter statistics")
        # The display profile passes through a float32 archive after masking.
        weights = chart_weights._normalize(weights, source).astype("<f4")
        weights = chart_weights._normalize(weights, source)
    else:
        if target["mode"] != "xyz" or saved.exists() or "filter" in target:
            raise ValueError("Expected a mask only for display grades")
        keep = np.ones(len(grade), bool)
    return weights, {part: keep & half for part, half in zip(PARTS, source.halves(), strict=True)}


def score_target(source, weights, target, grade, path, designs):
    weights, masks = domain(source, weights, target, grade, path)
    coverage = {part: {"retained": int(mask.sum()), "supported": int((mask & (weights > 0.)).sum())}
                for part, mask in masks.items()}
    records = {}
    if set(designs) != target["designs"].keys():
        raise ValueError("Incomplete set of frozen winners")
    for key, info in designs.items():
        d = model.Design.make(info["groups"], info["constants"], info["order"])
        if d.key != key:
            raise ValueError(f"Incorrect design key {key}")
        if not alt_select.applies(d, target["mode"]):
            if target["designs"][key]["winner"] != target["designs"][REFERENCE]["winner"]:
                raise ValueError(f"Output edit changed the frozen open winner for {key}")
            continue
        winner = target["designs"][key]["winner"]
        residual = np.load(path / key / "residuals.npy", allow_pickle=False)
        if residual.shape != (source.size, source.size, 3) or not np.isfinite(residual).all():
            raise ValueError(f"Invalid residuals for {key}")
        record = {"start": winner["start"], "screens_passed": all(s["passed"] for s in winner["screens"].values()),
                  "photo": {}, "uniform": {}}
        for part, mask in masks.items():
            rows = residual.reshape(-1, 3)[mask]
            observed = optimizer.replay_loss(rows, weights[mask])
            if not np.isclose(observed, winner[part]["loss"], rtol=1.e-9, atol=1.e-12):
                raise ValueError(f"Photo loss differs from frozen replay for {key} / {part}")
            plain = optimizer.statistics(rows)
            record["photo"][part] = {k: winner[part][k] for k in FIELDS}
            record["uniform"][part] = {k: plain[k] for k in FIELDS}
        records[key] = record
    for key in designs.keys() - records.keys():
        records[key] = {**records[REFERENCE], "reused": REFERENCE}
    return {"mode": target["mode"], "target_sha256": target["target_sha256"],
            "coverage": coverage, "designs": records}


def audit(chart, profile, grade, study):
    source = xyz.load_chart(chart)
    weights, details = chart_weights.load_profile(profile, source)
    report = study / "report.json"
    with report.open() as file:
        data = json.load(file)
    if (data["study"] != "control-alternatives" or data["baseline"] != REFERENCE
            or data["chart_sha256"] != source.digest or source.size != 256):
        raise ValueError("Expected the matching 256-chart control study")
    name = grade.stem
    target = data["targets"][name]
    control_report.target_info(name, target["mode"])
    if (_digest(grade) != target["target_sha256"] or target["name"] != grade.name
            or any(t["weights"]["weights_sha256"] != details["weights_sha256"]
                   for t in data["targets"].values() if t["mode"] == "xyz")):
        raise ValueError(f"Incorrect target or source photo profile for {name}")
    choices = {k: data[k] for k in ("baseline", "best", "best_eligible", "recommended")}
    choices.update({stage: pair["eligible"] for stage, pair in data["stage_best"].items()
                    if pair["eligible"] is not None})
    designs = {r["design"]: {**data["designs"][r["design"]], "photo_eligible": r["eligible"],
                             "controls": r["controls"]} for r in data["ranking"]}
    metadata = {"study_sha256": _digest(report), "chart_sha256": source.digest, "profile": details,
                "search": data["search"], "choices": choices, "designs": designs,
                "grades": {k: t["mode"] for k, t in data["targets"].items()}}
    del data
    return {"metadata": metadata, "name": name,
            "target": score_target(source, weights, target, xyz.read_image(grade, source.size), study / name, designs)}


def summary(targets, key, weighting, part):
    rows = {}
    for name, target in targets.items():
        entries = target["designs"]
        ref = entries[REFERENCE][weighting][part]
        row = entries[key][weighting][part]
        row["change_pct"] = control_scores.change(ref["loss"], row["loss"])
        rows[name] = row
    worst = max(rows, key=lambda name: rows[name]["change_pct"])
    return {**{k: float(np.mean([r[k] for r in rows.values()])) for k in FIELDS},
            "mean_change_pct": float(np.mean([r["change_pct"] for r in rows.values()])),
            "worst_change_pct": rows[worst]["change_pct"], "worst_grade": worst}


def collect(rows):
    data = rows[0]["metadata"]
    if any(row["metadata"] != data for row in rows):
        raise ValueError("Different studies in the same replay audit")
    targets = {row["name"]: row["target"] for row in rows}
    if (len(rows) != 9 or len(targets) != 9 or data["grades"].get(alt_dataset.DIRECT) != "aces"
            or list(data["grades"].values()).count("aces") != 7
            or {k: v["mode"] for k, v in targets.items()} != data["grades"]):
        raise ValueError("Expected every study grade exactly once")
    limit = data["search"]["regression_limit_pct"]
    for key, info in data["designs"].items():
        valid = not info["diagnostic"] and all(t["designs"][key]["screens_passed"] for t in targets.values())
        for weighting in ("photo", "uniform"):
            info[weighting] = {part: summary(targets, key, weighting, part) for part in PARTS}
        if info["photo_eligible"] != (valid and info["photo"]["holdout"]["worst_change_pct"] <= limit):
            raise ValueError(f"Eligibility changed for photo-selected {key}")
        info["uniform_eligible"] = valid and info["uniform"]["holdout"]["worst_change_pct"] <= limit
        info["eligible_both"] = info["photo_eligible"] and info["uniform_eligible"]
    return {**data, "targets": targets}


def markdown(data):
    choices, designs = data["choices"], data["designs"]
    search = data["search"]
    passing = sum(d["eligible_both"] for d in designs.values())
    lines = [
        "# Uniform replay of photo-weighted fits", "",
        f'The 256 × 256 study used {search["starts"]} starts and up to {search["max_iterations"]} iterations. '
        "This replay keeps the same training winners, controls and graded display masks. Uniform scoring gives "
        "every retained pixel the same weight, including pixels with zero photo mass.", "",
        "Changes compare mean squared modCAM16 UCS ΔE with each grade’s own reference. "
        "The average gives each grade equal weight. Worst is the largest holdout change across grades. "
        f'{passing} of {len(designs)} designs pass the original numerical and control checks and stay within '
        f'+{search["regression_limit_pct"]:g}% on every holdout grade under both weightings.', "",
        "## Frozen choices and stage orders", "",
        "| Original role | Design | Order | Photo fit | Uniform fit | Photo holdout | Uniform holdout | "
        "Worst photo | Worst uniform | Pass both |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    # List original choices, then the leading isolated order changes in the source report's order.
    selected = list(dict.fromkeys(choices.values()))
    if len(designs) <= 9:
        selected = list(designs)
    else:
        orders = [key for key, d in designs.items() if d["phase"] == "orders" and d["photo_eligible"]]
        selected.extend(key for key in orders[:6] if key not in selected)
    for key in selected:
        d = designs[key]
        roles = ", ".join(k.replace("_", " ") for k, v in choices.items() if v == key)
        values = [d[w][part]["mean_change_pct"] for part in PARTS for w in ("photo", "uniform")]
        values += [d[w]["holdout"]["worst_change_pct"] for w in ("photo", "uniform")]
        columns = " | ".join(f"{v:+.2f}%" for v in values)
        lines.append(f'| {roles or d["phase"]} | {d["label"]} | {d["order"]} | {columns} | '
                     f'{"yes" if d["eligible_both"] else "no"} |')
    lines += ["", "## Original recommendation by grade", "",
              "| Grade | Holdout pixels | With photo mass | Photo loss change | Uniform loss change | "
              "Uniform mean ΔE | Uniform P95 ΔE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, target in data["targets"].items():
        row = target["designs"][choices["recommended"]]
        coverage = target["coverage"]["holdout"]
        uniform = row["uniform"]["holdout"]
        lines.append(f'| {name} | {coverage["retained"]:,} | {coverage["supported"]:,} | '
                     f'{row["photo"]["holdout"]["change_pct"]:+.2f}% | {uniform["change_pct"]:+.2f}% | '
                     f'{uniform["mean_delta_e"]:.3f} | {uniform["p95_delta_e"]:.3f} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "grade", "study"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--result", type=Path, action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.result:
        data = collect([json.loads(path.read_text()) for path in args.result])
        (args.output_dir / "summary.md").write_text(markdown(data))
        output = "report.json"
    else:
        data = audit(args.chart, args.profile, args.grade, args.study)
        output = "metrics.json"
    (args.output_dir / output).write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
