"""Compare paired stage orders at matched training and scoring weights."""
from math import isfinite
from statistics import fmean

from . import alt_orders, control_scores


REFERENCE = alt_orders.REFERENCE
WEIGHTS = ("photo", "uniform")
CELLS = (("photo", "photo"), ("uniform", "uniform"), ("photo", "uniform"), ("uniform", "photo"))
FINALISTS = 8


def _cell(targets, code, part, training, scoring):
    changes, rows = {}, []
    for name, grade in targets.items():
        orders = grade["orders"]
        ref = orders[REFERENCE][training][part][scoring]["loss"]
        item = orders[code][training][part][scoring]
        if (not isfinite(ref) or ref <= 0.
                or any(not isfinite(item[k]) or item[k] < 0. for k in ("loss", "mean_delta_e", "p95_delta_e"))):
            raise ValueError(f"Invalid {part} metrics for {name} / {code} / {training} / {scoring}")
        changes[name] = control_scores.change(ref, item["loss"])
        rows.append(item)
    worst = max(changes, key=changes.get)
    return {**{k: fmean(r[k] for r in rows) for k in ("loss", "mean_delta_e", "p95_delta_e")},
            "changes_pct": changes, "mean_change_pct": fmean(changes.values()),
            "worst_grade": worst, "worst_change_pct": changes[worst]}


def _part(targets, code, part):
    result = {training: {score: _cell(targets, code, part, training, score) for score in WEIGHTS}
              for training in WEIGHTS}
    diagonal = [result[w][w] for w in WEIGHTS]
    cells = [result[t][s] for t, s in CELLS]
    result.update(joint_change_pct=fmean(c["mean_change_pct"] for c in diagonal),
                  worst_mean_change_pct=max(c["mean_change_pct"] for c in cells),
                  worst_diagonal_grade_pct=max(c["worst_change_pct"] for c in diagonal),
                  worst_grade_pct=max(c["worst_change_pct"] for c in cells))
    return result


def _shortlist(ranking, refined):
    """Choose distinct alternatives using only 256 holdout scores and numerical checks."""
    passing = [r for r in ranking if r["passed"] and r["code"] != REFERENCE]
    leaders = {}
    criteria = {
        "joint": lambda h: h["joint_change_pct"],
        "photo": lambda h: h["photo"]["photo"]["mean_change_pct"],
        "uniform": lambda h: h["uniform"]["uniform"]["mean_change_pct"],
        "minimax": lambda h: h["worst_mean_change_pct"],
    }
    for role, score in criteria.items():
        if passing:
            leaders[role] = min(passing, key=lambda r: score(r["holdout"]))["code"]
    if refined:
        return leaders, [], {}

    picks = {REFERENCE: ["reference"]}
    for role, code in leaders.items():
        picks.setdefault(code, []).append(role)

    def take(rows, reason):
        for row in rows:
            if len(picks) == FINALISTS:
                return
            if row["code"] not in picks:
                picks[row["code"]] = [reason]
                return

    creative = [r for r in passing if r["creative"]]
    take(creative, "split joint")
    take(sorted(creative, key=lambda r: r["holdout"]["worst_mean_change_pct"]), "split minimax")
    take(sorted(passing, key=lambda r: r["holdout"]["worst_grade_pct"]), "worst grade")
    # A failing order can fill a spare slot only after exhausting all passing orders.
    for row in [*passing, *sorted(ranking, key=lambda r: len(r["failures"]))]:
        if len(picks) == FINALISTS:
            break
        take([row], "joint fill" if row["passed"] else "diagnostic fill")
    return leaders, list(picks), picks


def summarize(targets, codes, refined=False):
    codes = list(codes)
    if (len(codes) != (FINALISTS if refined else 48) or len(set(codes)) != len(codes)
            or codes[0] != REFERENCE):
        raise ValueError("Expected distinct stage orders with the reference first")
    if (len(targets) != 9 or sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(t["orders"].keys() != set(codes) for t in targets.values())):
        raise ValueError("Expected all orders on two open and seven display grades")
    ranking = []
    limit = control_scores.REGRESSION_PCT
    for code in codes:
        # Preserve one failure per grade and objective for diagnostic backfill.
        failures = []
        for name, target in targets.items():
            for training in WEIGHTS:
                outcome = target["orders"][code][training]
                if not outcome["passed"]:
                    stages = [k for k, check in outcome.get("screens", {}).items() if not check["passed"]]
                    failures.append({"grade": name, "training": training, "stages": stages})
        holdout = _part(targets, code, "holdout")
        ranking.append({
            "code": code, "creative": any(token in "edncsPRLU" for token in code),
            "passed": not failures, "failures": failures,
            "eligible": not failures and holdout["worst_diagonal_grade_pct"] <= limit,
            "robust": not failures and holdout["worst_grade_pct"] <= limit,
            "fit": _part(targets, code, "fit"), "holdout": holdout,
        })
    ranking.sort(key=lambda r: (r["holdout"]["joint_change_pct"], r["code"]))
    leaders, selected, reasons = _shortlist(ranking, refined)
    if refined:
        # Keep every choice, flag and rank independent of the validation scores.
        for row in ranking:
            row["validation"] = _part(targets, row["code"], "validation")
    return {"targets": targets, "codes": codes, "ranking": ranking, "refined": refined,
            "regression_limit_pct": limit, "leaders": leaders, "next": selected, "reasons": reasons}


def _table(rows, part):
    lines = [
        "| Order | P→P | U→U | Joint | P→U | U→P | Worst grade | 256 checks |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        scores = row[part]
        values = [scores[t][s]["mean_change_pct"] for t, s in CELLS]
        values.insert(2, scores["joint_change_pct"])
        values.append(scores["worst_grade_pct"])
        status = ("diagnostic" if not row["passed"] else "all four" if row["robust"]
                  else "diagonal" if row["eligible"] else "regression")
        columns = " | ".join(f"{v:+.2f}%" for v in values)
        lines.append(f'| `{row["code"]}` | {columns} | {status} |')
    return lines


def _details(stage, check):
    # Display the failed screen's measurements. Only its own passed flag
    # determines eligibility, including checks with no scalar tolerance.
    tolerance = check.get("tolerance", 1.e-10 if stage == "output" else 1.e-8)
    limits = {
        "max_error": ("max error", "≤", tolerance),
        "max_ray_error": ("ray drift", "≤", 1.e-10),
        "max_brightness_error": ("brightness drift", "≤", tolerance if stage == "follow" else 1.e-10),
        "max_join_jump": ("join jump", "<", 1.e-3),
        "max_join_variation": ("join variation", "<", 1.e-7),
        "min_rate": ("min hue rate", ">", 0.),
        "min_gain": ("min gain", ">", 0.),
        "min_elasticity": ("min elasticity", ">", 0.),
    }
    details = []
    if check.get("failures"):
        count = check["failures"]
        tested = check.get("tested", check.get("chart", 0) + check.get("synthetic", 0))
        details.append(f"{count:,} of {tested:,} failed" if tested else f"{count:,} failed")
    for key, (label, comparison, bound) in limits.items():
        if key not in check:
            continue
        value = check[key]
        if value is None:
            details.append(f"{label} nonfinite")
        elif (key in ("max_error", "min_rate") or (comparison == "≤" and value > bound)
              or (comparison == "<" and value >= bound) or (comparison == ">" and value <= bound)):
            details.append(f"{label} {value:.5g} (require {comparison} {bound:g})")
    if "turn" in check and check["turn"] is not None and abs(check["turn"] - 360.) >= 1.e-8:
        details.append(f'turn error {abs(check["turn"] - 360.):.5g}° (require < 1e-08°)')
    if "min_slope" in check and check["min_slope"] is not None:
        details.append(f'min slope {check["min_slope"]:.5g} (floor {check["slope_bound"]:g})')
    if check.get("gradient_finite") is False:
        details.append("nonfinite gradient")
    if check.get("sign_preserved") is False:
        details.append("lightness sign changed")
    if "overlap" in check and check["overlap"] is None:
        details.append("invalid control sensitivities")
    return ", ".join(details) or "Failed numerical screen"


def _failure_table(data):
    rows = data["ranking"]
    if all(row["passed"] for row in rows):
        return ["All orders passed the numerical checks on the 256 chart."]
    lines = ["## Numerical failures on the 256 chart", ""]
    if any(row["code"] == REFERENCE and not row["passed"] for row in rows):
        lines += [f"**The reference `{REFERENCE}` failed numerical checks.** It remains the denominator "
                  "for the relative losses and counts as diagnostic.", ""]
    lines += ["| Order | Grade | Training | Stage | Measurements |", "|---|---|---|---|---|"]
    for row in rows:
        code = row["code"]
        for failure in row["failures"]:
            grade, weight = failure["grade"], failure["training"]
            prefix = f"| `{code}` | {grade} | {weight} |"
            screens = data["targets"][grade]["orders"][code][weight].get("screens", {})
            if not failure["stages"]:
                lines.append(prefix + " — | No stage details recorded |")
            for stage in failure["stages"]:
                lines.append(f"{prefix} {stage} | {_details(stage, screens[stage])} |")
    return lines


def markdown(data):
    rows = data["ranking"]
    lines = [
        "# Paired stage orders", "",
        "P uses photo weights. U gives each eligible pixel equal weight. Training precedes scoring in "
        "each column. Each percentage compares mean squared modCAM16 UCS ΔE with the reference trained "
        "and scored the same way. Grades contribute equally. Joint averages P→P and U→U. "
        "Worst grade covers every grade in all four columns. Lower is better.", "",
        "The 256 checks require numerical success in both fits on all grades. A diagnostic order failed "
        f'at least one check. The +{data["regression_limit_pct"]:g}% per-grade holdout limit applies to '
        "both matched columns for diagonal and to every column for all four. Regression means at least "
        "one matched column missed that limit.", "",
        "Linear is first. Output is last for display grades. W combines Warp, X combines Density and Hue, "
        "and H, D, E separate Hue, Density and Exposure. T includes Tone and Follow. B is Black Level and N "
        "is Toning. A combines Saturation and Compression, which S and C place separately. Lowercase "
        "letters denote two passes with a learned division of strength. P and R split primary and midpoint "
        "Density. L and U split the lower three and upper two Toning pairs.", "",
        "## Leaders on the 256 holdout", "",
        "Among numerically passing alternatives, compare the lowest joint change, each matched score "
        "and the smallest maximum of the four mean changes. These leaders can still have individual "
        "grade regressions.", "",
    ]
    lines.extend(f'- {role.capitalize()} `{code}`' for role, code in data["leaders"].items())
    if not data["leaders"]:
        lines.append("No alternative passed all numerical checks.")
    if data["refined"]:
        lines += ["", "## Independent 512 chart", "",
                  "Settings, leaders, check flags and row order are frozen before reporting this chart.", "",
                  *_table(rows, "validation")]
    else:
        lines += ["", "## Orders for refinement", "",
                  "Retain the reference and distinct leaders, then two additional split variants by joint "
                  "and minimax score and a remaining candidate by worst grade. Fill spare slots in joint "
                  "order. Beyond the required reference, use diagnostic fits only after exhausting the "
                  "numerically passing alternatives.", ""]
        for code in data["next"]:
            lines.append(f'- `{code}` ({", ".join(data["reasons"][code])})')
    lines += ["", *_failure_table(data), "", "## 256 holdout by joint change", "", *_table(rows, "holdout"), "",
              "## 256 training scores", "", *_table(rows, "fit")]
    if not data["refined"]:
        lines += ["", "Training scores use the settings after learning the shared layout. In the JSON, "
                  "`pre_placement_loss` and the start records describe the initial solve. "
                  "`loss` uses the final settings and the training objective for that fit."]
    return "\n".join(lines) + "\n"
