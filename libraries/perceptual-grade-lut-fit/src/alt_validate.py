"""Score settings frozen by the 256-chart study on independent 512-chart grades."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_dataset, alt_model as model, alt_select, alt_warp
from . import chart_fit, chart_weights, control_report, control_scores, linear, xyz


REFERENCE = model.BASELINE.key
BLOCK = 16384


def frozen_settings(entry, design):
    """Recover the fitted vector. Exported Warp EV may use a wider physical range."""
    winner = entry["winner"]
    start = winner["start"]
    if start is None:
        theta = design.reset
    else:
        matches = [r for r in entry["starts"] if r["start"] == start]
        if len(matches) != 1:
            raise ValueError(f"Expected one winning start {start} for {design.key}")
        theta = np.asarray(matches[0]["settings"], dtype=float)
    if theta.shape != design.reset.shape or not np.isfinite(theta).all():
        raise ValueError(f"Invalid winning vector for {design.key}")
    physical = alt_warp.physical(dict(design.edits).get("warp", ()), theta)
    if dict(zip(design.names(), physical.tolist(), strict=True)) != winner["settings"]:
        raise ValueError(f"Exported settings disagree with winning vector for {design.key}")
    return start, theta


def freeze(report):
    """Extract selected designs and starts before opening any validation image."""
    if report["study"] != "control-alternatives" or report["baseline"] != REFERENCE:
        raise ValueError("Expected an alternatives study with the original reference")
    choices = {k: report[k] for k in ("baseline", "best", "best_eligible", "recommended")}
    if "refine" in report.get("selection", {}):
        for i, key in enumerate(report["designs"], 1):
            choices[f"finalist_{i}"] = key
    for stage, pair in report["stage_best"].items():
        if pair["eligible"] is not None:
            choices[stage] = pair["eligible"]
    designs, info = {}, {}
    for key in dict.fromkeys(choices.values()):
        fields = report["designs"][key]
        design = model.Design.make(fields["groups"], fields["constants"], fields.get("order", model.DEFAULT_ORDER))
        if design.key != key:
            raise ValueError(f"Mismatched design for {key}")
        designs[key] = design
        info[key] = {**design.fields(), "label": fields["label"],
                     "roles": [k for k, chosen in choices.items() if key == chosen]}

    targets = {}
    for name, target in report["targets"].items():
        mode = target["mode"]
        control_report.target_info(name, mode)
        records = {key: frozen_settings(target["designs"][key], design)
                   for key, design in designs.items() if alt_select.applies(design, mode)}
        targets[name] = (mode, records)
    if (len(targets) != 9 or alt_dataset.DIRECT not in targets
            or sum(mode == "aces" for mode, _ in targets.values()) != 7):
        raise ValueError("Expected two open grades and seven display grades")
    return designs, targets, {"fit_chart_sha256": report["chart_sha256"], "choices": choices, "designs": info}


def _statistics(source, residual, keep, weights):
    def stats(mask, mass=None):
        return chart_fit._statistics(residual, mask, source.size, mass) if mask.any() else None

    weighted = {"full": stats(keep, weights)}
    for half, mask in zip(control_scores.PARTS, source.halves(), strict=True):
        weighted[half] = stats(keep & mask, weights)
    # Include the stress samples that have zero photo mass. Preserve the graded
    # display mask here too, even for samples on a signed or HDR source ramp.
    regions = {}
    for i, name in enumerate(source.regions):
        mask = keep & (source.region == i)
        regions[name] = {"pixels": int(mask.sum()), "unweighted": stats(mask)}
    return {"weighted": weighted, "unweighted": stats(keep), "regions": regions}


def score_target(source, scene, graded, weights, mode, designs, records):
    keep = np.ones(len(graded), dtype=bool)
    result = {"mode": mode, "designs": {}}
    if mode == "aces":
        keep = alt_dataset.rec709_mask(graded)
        weights, result["filter"] = alt_dataset.restrict(source, weights, graded)
    # Rebalance the halves *after* applying this grade's mask.
    mass = .5 * chart_weights._normalize(weights, source)
    result.update(retained=int(keep.sum()), supported=int(np.count_nonzero(mass)))
    target = chart_fit.target_coordinates(graded[keep], mode)
    residual = np.empty_like(scene)
    for key, design in designs.items():
        if not alt_select.applies(design, mode):
            result["designs"][key] = {**result["designs"][REFERENCE], "reused": REFERENCE}
            continue
        start, theta = records[key]
        # The fixed block size bounds JAX temporaries and reuses the same
        # compiled transform across grades with different retained populations.
        for offset in range(0, len(scene), BLOCK):
            part = slice(offset, offset + BLOCK)
            _, coords = model.render(theta, scene[part], mode=mode, design=design)
            residual[part] = coords
        residual[keep] -= target
        if not np.isfinite(residual[keep]).all():
            raise ValueError(f"Nonfinite validation residual for {key}")
        result["designs"][key] = {"start": start, **_statistics(source, residual, keep, mass)}
    return result


def _average(entries):
    return {k: float(np.mean([s[k] for s in entries]))
            for k in ("loss", "mean_delta_e", "p95_delta_e", "max_delta_e")}


def summarize(data):
    """Compare against each grade's own reference. Never rerank or replace the frozen choices."""
    for key, info in data["designs"].items():
        entries = []
        for grade in data["targets"].values():
            selected = grade["designs"][key]
            before = grade["designs"][REFERENCE]["weighted"]["full"]["loss"]
            entries.append(selected)
            selected["change_pct"] = control_scores.change(before, selected["weighted"]["full"]["loss"])
        info["mean_change_pct"] = float(np.mean([e["change_pct"] for e in entries]))
        info["weighted"] = _average([e["weighted"]["full"] for e in entries])
        info["regions"] = {}
        for region in entries[0]["regions"]:
            samples = [e["regions"][region]["unweighted"] for e in entries]
            present = [s for s in samples if s is not None]
            info["regions"][region] = {"grades": len(present),
                                       "unweighted": _average(present) if present else None}


def markdown(data):
    recommended = data["choices"]["recommended"]
    designs = data["designs"]
    lines = [
        "# Independent 512 × 512 validation", "",
        "All starts and controls were frozen on the 256 × 256 chart. Both validation halves have equal photo "
        "weight. Only display targets exclude pixels whose graded linear Rec.709 values fall outside [0, 1]. "
        "Each grade contributes equally to mean percentage changes in squared modCAM16 UCS ΔE loss.", "",
        "| 256-chart role | Design | Loss vs reference | Mean ΔE | Mean P95 ΔE |",
        "|---|---|---:|---:|---:|",
    ]
    for info in designs.values():
        score = info["weighted"]
        roles = ", ".join(k.replace("_", " ") for k in info["roles"])
        lines.append(f'| {roles} | {info["label"]} | {info["mean_change_pct"]:+.2f}% | '
                     f'{score["mean_delta_e"]:.3f} | {score["p95_delta_e"]:.3f} |')
    lines += ["", "## Frozen recommendation by grade", "",
              "| Grade | Retained pixels | Reference loss | Recommended loss | Change |",
              "|---|---:|---:|---:|---:|"]
    for name, grade in data["targets"].items():
        ref = grade["designs"][REFERENCE]["weighted"]["full"]["loss"]
        winner = grade["designs"][recommended]
        lines.append(f'| {name} | {grade["retained"]:,} | {ref:.4f} | '
                     f'{winner["weighted"]["full"]["loss"]:.4f} | {winner["change_pct"]:+.2f}% |')
    lines += ["", "## Unweighted source regions", "",
              "Means include each grade with retained samples and all retained pixels regardless of photo mass.", "",
              "| Region | Grades | Reference ΔE | Recommended ΔE | Reference P95 | Recommended P95 |",
              "|---|---:|---:|---:|---:|---:|"]
    for region, item in designs[recommended]["regions"].items():
        after = item["unweighted"]
        before = designs[REFERENCE]["regions"][region]["unweighted"]
        if after is None:
            lines.append(f"| {region} | 0 | — | — | — | — |")
            continue
        lines.append(f'| {region} | {item["grades"]} | {before["mean_delta_e"]:.3f} | '
                     f'{after["mean_delta_e"]:.3f} | {before["p95_delta_e"]:.3f} | {after["p95_delta_e"]:.3f} |')
    return "\n".join(lines) + "\n"


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate(chart, grades, profile, report):
    # Release the large search history and response curves before rendering.
    with report.open() as file:
        designs, targets, data = freeze(json.load(file))
    source = xyz.load_chart(chart)
    sampling = json.loads((chart / "metadata.json").read_text())["sampling"]
    if (source.size != 512 or sampling["profile"] != "validation-regions"
            or source.digest == data["fit_chart_sha256"]):
        raise ValueError("Expected an independent 512 × 512 validation chart")
    weights, details = chart_weights.load_profile(profile, source)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    data.update(report_sha256=_digest(report), chart_sha256=source.digest, size=source.size,
                weights=details, targets={})
    for name, (mode, records) in targets.items():
        path = grades / (name + ".exr")
        graded = xyz.read_image(path, source.size)
        result = score_target(source, scene, graded, weights, mode, designs, records)
        data["targets"][name] = dict(result, target_sha256=_digest(path))
    summarize(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grades", "profile", "report", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = validate(args.chart, args.grades, args.profile, args.report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "validation.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    (args.output_dir / "validation.md").write_text(markdown(data), encoding="utf-8")


if __name__ == "__main__":
    main()
