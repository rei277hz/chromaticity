"""Detailed paired shadow slope comparison, separate from landmark selection."""
import argparse
from pathlib import Path
from statistics import fmean

from . import alt_order_run as run, f9_selection, f9_transition as study, warp_report


REFERENCE = f9_selection.REFERENCE


def summarize(jobs):
    if len(jobs) != 1 + len(study.axis.KINDS) or jobs[0]["placement"] is not None:
        raise ValueError("Incomplete F9 slope comparison")
    reference = jobs[0]["result"]
    targets, costs, rows = {}, {}, []
    for code, job in zip((REFERENCE, *study.axis.KINDS), jobs, strict=True):
        p, result = job["placement"], job["result"]
        if p is not None and code != p["kind"]:
            raise ValueError("Unmatched slope placement")
        if result is None:
            if not p["reason"]:
                raise ValueError("Missing slope fit")
            continue
        if (result["chart"] != reference["chart"] or result["validation_chart"] != reference["validation_chart"]
                or result["targets"].keys() != reference["targets"].keys() or len(result["targets"]) != 9):
            raise ValueError("Unmatched slope chart")
        a = result["design"]["locations"][5]
        if p and (p["reason"] or p["rounded"] != a or [round(v["a"], 6) for v in p["neighbors"]] != [a-5., a, a+5.]):
            raise ValueError("Unsupported slope estimate")
        costs[code] = result["costs"]
        for name, grade in result["targets"].items():
            row = targets.setdefault(name, dict(mode=grade["mode"], orders={}))
            row["orders"][code] = grade["values"]
        rows.append(dict(code=code, a=a, response=result["response"]))
    for row in rows:
        code = row["code"]
        row["views"] = f9_selection.work(costs, code)
        errors = [f'{r["grade"]} / {r["training"]} failed {", ".join(r["stages"])}'
                  for r in warp_report._failures(targets, code)]
        row["safe"] = not errors
        row["role"] = "Reference" if code == REFERENCE else "Slope"
        for part in ("holdout", "validation"):
            row[part] = f9_selection.matched_scores(targets, code, part)
            errors.extend(f9_selection.guard(row[part], part))
        errors.extend(f"{name} exceeds 105% work" for name, v in row["views"].items()
                      if v["savings_pct"] < -5. - f9_selection.EPS)
        row["failures"] = errors
        highlights = []
        for grade in targets.values():
            for k in run.OBJECTIVES:
                def loss(c):
                    return grade["orders"][c][k]["validation_regions"]["loss"]
                if loss(REFERENCE):
                    highlights.append(loss(code) / loss(REFERENCE))
        row["highlight_change_pct"] = 100. * (fmean(highlights) - 1.) if highlights else None
        row["highlight_cells"] = len(highlights)
    rows.sort(key=lambda r: r["holdout"]["joint_change_pct"])
    return dict(ranking=rows, leaders=f9_selection.leaders(rows),
                raw_leaders=f9_selection.leaders(rows, metric="mean_delta_e_squared"),
                placements=[j["placement"] for j in jobs[1:]], targets=targets, costs=costs,
                chart=reference["chart"], validation_chart=reference["validation_chart"])


def table(data):
    leaders = data["leaders"]
    lines = [
        "# Shadow Slope Transition", "",
        f'Among numerically sound rounded alternatives the relative 256 holdout leader is {leaders["holdout"] or "unavailable"} '
        f'and the 512 validation leader is {leaders["validation"] or "unavailable"}.', "",
        f'By raw mean ΔE² the corresponding leaders are {data["raw_leaders"]["holdout"] or "unavailable"} '
        f'and {data["raw_leaders"]["validation"] or "unavailable"}. '
        'The study ranks by the mean relative change over all 18 matched grade and weighting pairs.', "",
        "This separate experiment varies only the Compression axis and its shared A on the standard F9-044 "
        "layout. First fit A and each cell’s three Compression sliders on the training half, with three "
        "starting positions. Refit the nearest 5 Jₐ tick and both neighbors. Boundary fits and ticks "
        "without two neighbors are excluded. Refit all active grade controls independently with 32 starts "
        "and up to 750 steps. The original reference uses the matching calibration fits.", "",
        "The smooth laws have no cutoff. A is their 50% response point. For the other laws it marks full "
        "response. The response column gives the fraction of the selected slope at Jₐ 50, 100 and 200. "
        "Highlights use source Y ≥ 1 on the 512 chart. The changes compare matched ΔE² to F9-044.", "",
        "| Axis | A | Response | 256 mean | 256 worst | 512 mean | 512 worst | 256 ΔE² | 512 ΔE² | Highlights | Display CPU / GPU | Open CPU / GPU | Checks |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in data["ranking"]:
        def costs(path):
            return " / ".join(str(row["views"][w + "_" + path]["cost"]) for w in ("cpu", "gpu"))
        h, v = row["holdout"], row["validation"]
        response = " / ".join(f'{row["response"][j]:.1%}' for j in ("50", "100", "200"))
        change = row["highlight_change_pct"]
        highlights = "—" if change is None else f"{change:+.3f}%"
        lines.append(f'| {row["code"]} | {row["a"]:.4g} | {response} | {h["joint_change_pct"]:+.3f}% '
                     f'| {h["worst_diagonal_grade_pct"]:+.3f}% | {v["joint_change_pct"]:+.3f}% '
                     f'| {v["worst_diagonal_grade_pct"]:+.3f}% | {h["mean_delta_e_squared"]:.4f} '
                     f'| {v["mean_delta_e_squared"]:.4f} | {highlights} | {costs("display")} '
                     f'| {costs("open")} | {"<br>".join(row["failures"]) or "Pass"} |')
    lines.append("")
    for entry in data["placements"]:
        if entry["reason"]:
            lines.append(f'- Excluded {entry["kind"]} at A = {entry["best"]["a"]:.5g} ({entry["reason"]}).')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = summarize([run.read(p) for p in args.result])
    run.save(args.output_dir, report, "report.json")
    (args.output_dir / "summary.md").write_text(table(report))


if __name__ == "__main__":
    main()
