"""Re-evaluate the six A02 refinements and incumbent at the standard's tolerance."""
import argparse
from pathlib import Path
from statistics import fmean

from . import a02_model, a02_validation as validation, alt_order_run as run, f9_fit, f9_model, warp_report
from .a02_highlights import CODE, ROUNDTRIP_TOLERANCE


def record(code, data):
    targets = data["targets"]
    fits = list(validation._fits(targets, code))
    if len(fits) != 18:
        raise ValueError(f"Incomplete A02 review for {code}")
    stages = dict(validation._stages(fits))
    if any(v["tolerance"] != (1.e-10 if k == "output" else ROUNDTRIP_TOLERANCE) for k, v in stages.items()):
        raise ValueError(f"Stale screen tolerance for {code}")
    failures = [dict(grade=g, training=w, stage=k, **check)
                for g, w, fit in fits for k, check in fit["screens"].items() if not check["passed"]]
    return dict(code=code, chart=data["chart"], validation_chart=data["validation_chart"], stages=stages,
                passed_fits=sum(fit["passed"] for _, _, fit in fits), failures=failures,
                quality={part: fmean(fit[part][w]["loss"] for _, w, fit in fits) for part in validation.CHARTS})


def recheck(args):
    run.pin(args.slot, args.lanes)
    data = run.read(args.historical)
    if tuple(data["budgets"]["final"]) != f9_fit.BUDGET["final"]:
        raise ValueError("Expected the final A02 search budget")
    design = f9_model.Design.read(data["designs"][args.code])
    validation._replay_archive(args, data["targets"], args.code, design, data["chart"], data["validation_chart"])
    return record(args.code, data)


def compare(standard, historical, rows):
    """Keep the original F9-044 denominator and also compare to the new standard directly."""
    targets = historical["targets"]
    for name, row in targets.items():
        fresh = standard["targets"][name]
        if any(fresh[k] != row[k] for k in ("mode", "validation_sha256", "validation_retained")):
            raise ValueError(f"Unmatched A02 grade for {name}")
        row["orders"][CODE] = fresh["orders"][CODE]
    for row in rows:
        row["relative"] = {
            ref: {part: warp_report._scores(targets, row["code"], ref, part) for part in validation.CHARTS}
            for ref in ("f9-044", CODE)}


def markdown(rows):
    if ([r["code"] for r in rows] != [CODE, "A02", *a02_model.FAMILIES]
            or len({(r["chart"], r["validation_chart"]) for r in rows}) != 1):
        raise ValueError("Expected the standard and seven matched A02 comparisons")
    lines = [
        "# A02 numerical review", "",
        f"Round-trip tolerance {ROUNDTRIP_TOLERANCE:g}. Each design uses the original 18 winning fits. "
        "Scores are mean matched modCAM16 UCS ΔE². Lower is better. "
        "The full AP1 round trip and individual stage checks can flag the same color.", "",
        "| Model | Passing fits | Open failures | Hue/Density failures | 256 holdout | 512 validation |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        stage, quality = row["stages"], row["quality"]
        lines.append(f'| {row["code"]} | {row["passed_fits"]}/18 | {stage["open_roundtrip"]["failures"]} '
                     f'| {stage["hue_density"]["failures"]} | {quality["holdout"]:.5f} | {quality["validation"]:.5f} |')
    lines.extend(["", "## Matched change in ΔE²", "",
                  "The study limits are +1% on average and +5% on any matched fit relative to F9-044.", "",
                  "| Model | 256 vs F9 | 512 vs F9 | Worst 512 vs F9 | 256 vs standard | 512 vs standard |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in rows:
        ref, standard = (row["relative"][k] for k in ("f9-044", CODE))
        lines.append(f'| {row["code"]} | {ref["holdout"]["joint_change_pct"]:+.3f}% '
                     f'| {ref["validation"]["joint_change_pct"]:+.3f}% '
                     f'| {ref["validation"]["worst_diagonal_grade_pct"]:+.3f}% '
                     f'| {standard["holdout"]["joint_change_pct"]:+.3f}% '
                     f'| {standard["validation"]["joint_change_pct"]:+.3f}% |')
    lines.extend(["", "## Remaining failures", "",
                  "| Model | Grade | Training | Check | Chart | Probes | Maximum error |",
                  "|---|---|---|---|---:|---:|---:|"])
    for row in rows:
        for f in row["failures"]:
            lines.append(f'| {row["code"]} | {f["grade"]} | {f["training"]} | {f["stage"]} '
                         f'| {f["chart_failures"]} | {f["probe_failures"]} | {validation._error(f["max_error"])} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--input", nargs=3, action="append")
    for name in ("chart", "validation", "validation-grades", "validation-profile", "standard"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--code", choices=("A02", *a02_model.FAMILIES))
    parser.add_argument("--slot", type=int)
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--result", type=Path, action="append")
    args = parser.parse_args()
    if args.standard:
        standard = run.read(args.standard)
        rows = [record(CODE, standard), *(run.read(path) for path in args.result)]
        compare(standard, run.read(args.historical), rows)
        summary = markdown(rows)
        run.save(args.output_dir, rows, "report.json")
        (args.output_dir / "summary.md").write_text(summary)
    else:
        run.save(args.output_dir, recheck(args))


if __name__ == "__main__":
    main()
