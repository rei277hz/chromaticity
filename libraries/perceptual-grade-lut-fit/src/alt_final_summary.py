"""Compare the original refined control combinations under both training objectives."""
from . import alt_order_summary as paired, control_scores


REFERENCE = paired.REFERENCE


def _guards(scores, limit):
    # Grade limits are descriptive on the independent chart. Only the 256
    # holdout and numerical checks determine eligibility.
    return {"diagonal": scores["worst_diagonal_grade_pct"] <= limit,
            "all_four": scores["worst_grade_pct"] <= limit}


def summarize(targets, designs):
    codes = list(designs)
    if len(codes) < 2 or codes != [REFERENCE, *(f"F{i}" for i in range(2, len(codes) + 1))]:
        raise ValueError("Expected the original reference followed by numbered finalists")
    if (len(targets) != 9 or sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(t["orders"].keys() != designs.keys() for t in targets.values())):
        raise ValueError("Expected all finalists on two open and seven display grades")
    limit = control_scores.REGRESSION_PCT
    ranking = []
    for code in codes:
        failures = []
        for name, target in targets.items():
            for objective in paired.WEIGHTS:
                outcome = target["orders"][code][objective]
                if not outcome["passed"]:
                    stages = [s for s, check in outcome["screens"].items() if not check["passed"]]
                    failures.append({"grade": name, "training": objective, "stages": stages})
        holdout = paired._part(targets, code, "holdout")
        guards = _guards(holdout, limit)
        ranking.append({"code": code, "passed": not failures, "failures": failures,
                        "eligible": not failures and guards["diagonal"],
                        "robust": not failures and guards["all_four"],
                        "fit": paired._part(targets, code, "fit"), "holdout": holdout})
    # Stable ties preserve the original selection order, including designs
    # with the same stage order but different curves and control counts.
    ranking.sort(key=lambda row: row["holdout"]["joint_change_pct"])
    for row in ranking:
        row["validation"] = paired._part(targets, row["code"], "validation")
        for part in ("holdout", "validation"):
            row[part]["within_limit"] = _guards(row[part], limit)
    alternatives = [r for r in ranking if r["code"] != REFERENCE]
    counts = {flag: sum(r[flag] for r in alternatives) for flag in ("passed", "eligible", "robust")}
    counts["total"] = len(alternatives)
    for part in ("holdout", "validation"):
        counts[part] = {key: sum(r[part]["within_limit"][key] for r in alternatives)
                        for key in ("diagonal", "all_four")}
    return {"targets": targets, "designs": designs, "ranking": ranking, "alternatives": counts,
            "starts": 32, "max_iterations": 750, "regression_limit_pct": limit}


def _means(scores):
    values = [scores[t][s]["mean_change_pct"] for t, s in paired.CELLS]
    values.insert(2, scores["joint_change_pct"])
    return " | ".join(f"{v:+.2f}%" for v in values)


def _table(rows, part):
    lines = [
        "| ID | P→P | U→U | Joint | P→U | U→P | Worst P→P grade | Worst U→U grade | Worst of four | Grade limit |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for row in rows:
        scores = row[part]
        checks = scores["within_limit"]
        status = "all four" if checks["all_four"] else "diagonal" if checks["diagonal"] else "exceeded"
        worst = []
        for w in paired.WEIGHTS:
            cell = scores[w][w]
            grade = "all tied" if row["code"] == REFERENCE else cell["worst_grade"]
            worst.append(f'{grade} {cell["worst_change_pct"]:+.2f}%')
        lines.append(f'| `{row["code"]}` | {_means(scores)} | {worst[0]} | {worst[1]} | '
                     f'{scores["worst_grade_pct"]:+.2f}% | {status} |')
    return lines


def markdown(data):
    rows = data["ranking"]
    counts = data["alternatives"]
    n = counts["total"]
    limit = data["regression_limit_pct"]
    lines = [
        "# Refined control combinations under photo and uniform training", "",
        "The original photo-weighted study selected these models and their shared constants. "
        "Both objectives keep those choices fixed. Each grade uses 32 starts and up to 750 iterations. "
        "P uses the 26-photo profile. U gives every eligible pixel equal weight. Both retain the same "
        "graded Rec.709 mask on display targets, including eligible colors from HDR and negative inputs.", "",
        "The first letter gives the training objective and the second gives the scoring weights. Each "
        "percentage compares mean squared modCAM16 UCS ΔE against the reference trained and scored the "
        "same way. Grades contribute equally. The 256 holdout ranking uses only the joint score, which "
        "averages P→P and U→U. Lower is better.", "",
        f"The per-grade limit is +{limit:g}%. Diagonal checks P→P and U→U. All four also checks P→U "
        "and U→P. The worst of four covers every grade and weighting combination. The tables show "
        "the grade limit separately from numerical checks.", "",
        f'Excluding the reference, {counts["passed"]}/{n} alternatives pass the numerical checks. '
        f'{counts["eligible"]}/{n} pass those checks and the diagonal holdout limit. '
        f'{counts["robust"]}/{n} pass those checks and the holdout limit in all four comparisons.', "",
        "## Models in the original selection order", "",
        "| ID | Order | XYZ controls | Display controls | Numerical checks | Fitted design |",
        "|---|---|---:|---:|---|---|",
    ]
    by_code = {r["code"]: r for r in rows}
    for code, design in data["designs"].items():
        controls = design["controls"]
        label = design["label"].replace("|", "\\|")
        result = "passed" if by_code[code]["passed"] else "failed"
        lines.append(f'| `{code}` | `{design["order"]}` | {controls["xyz"]} | {controls["aces"]} | '
                     f'{result} | {label} |')
    for part, heading in (("holdout", "256 holdout"), ("validation", "Independent 512 chart")):
        lines.extend(["", f"## {heading}", ""])
        if part == "validation":
            lines += ["The settings, ranking and eligibility decisions were frozen before this comparison.", ""]
        lines += [f'Among the alternatives, {counts[part]["diagonal"]}/{n} stay within the diagonal limit '
                  f'and {counts[part]["all_four"]}/{n} within the limit in all four comparisons.',
                  "", *_table(rows, part)]
    lines += ["", "## 256 training scores", "",
              "| ID | P→P | U→U | Joint | P→U | U→P |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f'| `{row["code"]}` | {_means(row["fit"])} |')
    lines += ["", *(line.replace("| Order |", "| ID |").replace("All orders passed", "All models passed")
                     for line in paired._failure_table(data))]
    return "\n".join(lines) + "\n"
