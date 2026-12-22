"""Screen Warp alternatives and compare their holdout quality with estimated Grade work."""
from math import isclose, isfinite
from statistics import fmean

from . import alt_order_summary as paired, warp_cost
from .warp_model import CONTROLS as PARENTS, FAMILIES


REFERENCE = "split"
PATHS = {"display": ("display",), "open": ("open", "inverse")}
VIEWS = {f"{device}_{name}": (device, paths) for name, paths in PATHS.items() for device in ("cpu", "gpu")}


def _scores(targets, code, reference, part):
    # Use the paired-order statistic with a local denominator. The comparison
    # against the family parent divides each grade by that parent's own loss.
    matched = {name: {"orders": {"candidate": t["orders"][code], paired.REFERENCE: t["orders"][reference]}}
               for name, t in targets.items()}
    scores = paired._part(matched, "candidate", part)
    scores["mode_change_pct"] = {
        mode: fmean(scores[w][w]["changes_pct"][name] for name, t in targets.items()
                    if t["mode"] == mode for w in paired.WEIGHTS)
        for mode in ("aces", "xyz")}
    return scores


def _failures(targets, code):
    failures = []
    for name, t in targets.items():
        for training in paired.WEIGHTS:
            result = t["orders"][code][training]
            failed = [s for s, check in result.get("screens", {}).items() if not check["passed"]]
            if failed or not result["passed"]:
                failures.append({"grade": name, "training": training, "stages": failed})
    return failures


def _work(costs, device, paths, scale):
    value = sum(costs[path][device] if scale is None else costs[path]["sensitivity"][device][scale]
                for path in paths)
    if not isfinite(value) or value <= 0.:
        raise ValueError(f"Invalid per-pixel cost for {device} / {paths} / {scale}")
    return value


def _frontier(rows, designs, work):
    """Find the cheapest options at each quality, retaining exact ties."""
    results = {}
    for row in rows:
        code = row["code"]
        parent = designs[code]["parent"]
        cost, ref = work[code], work[REFERENCE]
        # Exactly 20% savings still requires the stricter grade guard.
        limit = 10. if 5 * cost < 4 * ref else 5.
        holdout = row["holdout"]
        results[code] = {
            "cost": cost, "savings_pct": 100. * (ref - cost) / ref,
            "parent_savings_pct": 100. * (work[parent] - cost) / work[parent] if parent else None,
            "limit_pct": limit,
            # Ratios such as 1.05 can produce 5.000000000000004 percent.
            "eligible": row["passed"] and holdout["worst_diagonal_grade_pct"] <= limit + 1.e-12,
            "robust": row["passed"] and holdout["worst_grade_pct"] <= limit + 1.e-12,
            "pareto": False,
        }
    candidates = {r["code"]: (r["holdout"]["joint_change_pct"], work[r["code"]])
                  for r in rows if results[r["code"]]["eligible"]}
    for code, (loss, cost) in candidates.items():
        results[code]["pareto"] = not any(
            other_loss <= loss and other_cost <= cost and (other_loss < loss or other_cost < cost)
            for other_loss, other_cost in candidates.values())
    return results


def _compare_costs(rows, designs, costs):
    frontier = {}
    for view, (device, paths) in VIEWS.items():
        scenarios = {}
        for scale in (None, "half", "double"):
            work = {code: _work(cost, device, paths, scale) for code, cost in costs.items()}
            scenarios[scale] = _frontier(rows, designs, work)
        frontier[view] = [code for code, item in scenarios[None].items() if item["pareto"]]
        for row in rows:
            code = row["code"]
            item = scenarios[None][code]
            row["views"][view] = {
                **item, "setup": sum(costs[code][path]["setup"][device] for path in paths),
                "sensitivity": {w: scenarios[w][code] for w in ("half", "double")},
            }
    return frontier


def shortlist(data):
    """Preserve the seven controls, then four distinct alternatives per family."""
    def priority(row):
        return (not any(v["eligible"] for v in row["views"].values()), not row["passed"], len(row["failures"]))

    def joint(row):
        return row["holdout"]["joint_change_pct"]

    criteria = (
        joint,
        lambda r: r["holdout"]["photo"]["photo"]["mean_change_pct"],
        lambda r: r["holdout"]["uniform"]["uniform"]["mean_change_pct"],
        lambda r: -fmean(v["savings_pct"] for v in r["views"].values()),
    )
    selected = list(PARENTS)
    for family in FAMILIES:
        pool = [r for r in data["ranking"] if data["designs"][r["code"]]["parent"] == family]
        if len(pool) < len(criteria):
            raise ValueError(f"Missing Warp alternatives for {family}")
        for score in criteria:
            best = min(pool, key=lambda r: (priority(r), score(r), joint(r), r["code"]))
            selected.append(best["code"])
            pool.remove(best)
    return selected


def summarize(targets, designs, costs):
    if (not set(PARENTS).issubset(designs) or costs.keys() != designs.keys()
            or any(designs[k]["parent"] is not None for k in PARENTS)
            or any(designs[k]["parent"] not in FAMILIES for k in designs.keys() - set(PARENTS))):
        raise ValueError("Expected the seven parents and a cost trace for each Warp design")
    if (len(targets) != 9 or sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(t["orders"].keys() != designs.keys() for t in targets.values())):
        raise ValueError("Expected every Warp design on two open and seven display grades")
    validation = {"validation" in pair[w] for t in targets.values()
                  for pair in t["orders"].values() for w in paired.WEIGHTS}
    if len(validation) != 1:
        raise ValueError("Incomplete independent chart comparison")

    rows = []
    for code, design in designs.items():
        failures = _failures(targets, code)
        parent = design["parent"]
        row = {"code": code, "passed": not failures, "failures": failures, "views": {},
               "parent": {} if parent else None}
        for part in ("fit", "holdout"):
            row[part] = _scores(targets, code, REFERENCE, part)
            if parent:
                row["parent"][part] = _scores(targets, code, parent, part)
        rows.append(row)
    rows.sort(key=lambda r: (r["holdout"]["joint_change_pct"], r["code"]))
    pareto = _compare_costs(rows, designs, costs)
    data = {"targets": targets, "designs": designs, "costs": costs, "weights": warp_cost.WEIGHTS,
            "reference": REFERENCE, "ranking": rows, "pareto": pareto, "refined": validation.pop()}
    data["next"] = [] if data["refined"] else shortlist(data)
    if data["refined"]:
        # Freeze the complete selection, including all sensitivity scenarios,
        # before reading a single independent score.
        for row in rows:
            code = row["code"]
            row["validation"] = _scores(targets, code, REFERENCE, "validation")
            parent = designs[code]["parent"]
            if parent:
                row["parent"]["validation"] = _scores(targets, code, parent, "validation")
    return data


def _quality(rows, part, *, parent=False):
    lines = [
        "| Model | P→P | U→U | Joint | P→U | U→P | Display joint | Open joint | Worst matched | Worst of four |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        if parent and not row["parent"]:
            continue
        scores = (row["parent"] if parent else row)[part]
        values = [scores[t][s]["mean_change_pct"] for t, s in paired.CELLS]
        values.insert(2, scores["joint_change_pct"])
        values.extend(scores["mode_change_pct"][m] for m in ("aces", "xyz"))
        columns = " | ".join(f"{v:+.2f}%" for v in values)
        w = max(paired.WEIGHTS, key=lambda k: scores[k][k]["worst_change_pct"])
        worst = scores[w][w]
        detail = "all tied" if row["code"] == REFERENCE else (
            f'{worst["worst_grade"]} {w} {worst["worst_change_pct"]:+.2f}%')
        lines.append(f'| `{row["code"]}` | {columns} | {detail} | {scores["worst_grade_pct"]:+.2f}% |')
    return lines


def _regional_changes(target, code, objective):
    """Decompose a grade change using one full-grade denominator for every region."""
    ref = target["orders"][REFERENCE][objective]
    candidate = target["orders"][code][objective]
    before, after = ref["validation_regions"], candidate["validation_regions"]
    if before.keys() != after.keys():
        raise ValueError("Mismatched validation regions")
    for pair in (ref, candidate):
        regions = pair["validation_regions"].values()
        if (not isclose(sum(r["mass"] for r in regions), 1.) or
                not isclose(sum(r["contribution"] for r in regions), pair["validation"][objective]["loss"])):
            raise ValueError("Region contributions must sum to the matched validation loss")
    loss = ref["validation"][objective]["loss"]
    return {k: 100. * (after[k]["contribution"] - record["contribution"]) / loss
            for k, record in before.items()}


def _regions(data):
    sample = next(iter(data["targets"].values()))
    names = list(sample["orders"][REFERENCE]["photo"]["validation_regions"])
    lines = ["", "### Where the largest validation regression occurs", "",
             "Each row uses the model’s worst matched grade and weighting. A region’s contribution "
             "is its change in weighted squared error divided by the full reference loss for that grade. "
             "The columns sum to the grade change, in percentage points, before rounding.", "",
             "| Model | Grade | Weight | Change | " + " | ".join(names) + " |",
             "|---|---|---|---:|" + "---:|" * len(names)]
    for row in data["ranking"]:
        code = row["code"]
        if code == REFERENCE:
            continue
        result = row["validation"]
        w = max(paired.WEIGHTS, key=lambda k: result[k][k]["worst_change_pct"])
        worst = result[w][w]
        grade = worst["worst_grade"]
        values = _regional_changes(data["targets"][grade], code, w)
        detail = " | ".join(f"{values[name]:+.2f}" for name in names)
        lines.append(f'| `{code}` | {grade} | {w} | {worst["worst_change_pct"]:+.2f}% | {detail} |')
    return lines


def _cost_tables(data):
    lines = [
        "## Sensitivity to operation weights", "",
        "Only pixel-dependent operations count toward savings. The estimates use the scalar operations "
        "in the JAX trace before backend optimization. They describe relative work. Actual timings "
        "depend on hardware and compiler decisions.", "",
        "| Operation | CPU weight | GPU weight |", "|---|---:|---:|",
    ]
    for operation, cpu in data["weights"]["cpu"].items():
        lines.append(f'| {operation} | {cpu} | {data["weights"]["gpu"][operation]} |')
    lines += ["", "Half and double scale all weights above one together, including those of the reference. "
              "Each scenario recalculates savings, eligibility and the Pareto frontier. A star marks the "
              "frontier, a tick marks other eligible results and a dash indicates a failed check or grade "
              "regression. Positive savings mean less work.", ""]

    def saving(item):
        status = "★" if item["pareto"] else "✓" if item["eligible"] else "–"
        return f'{item["savings_pct"]:+.2f}% {status}'

    for view in VIEWS:
        lines += [f"### {view}", "",
                  "| Model | Work | Setup | Saved vs parent | Saved vs split | Limit | Half | Double |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in data["ranking"]:
            item = row["views"][view]
            pct = item["parent_savings_pct"]
            own = "—" if pct is None else f"{pct:+.2f}%"
            sensitivity = item["sensitivity"]
            lines.append(f'| `{row["code"]}` | {item["cost"]:g} | {item["setup"]:g} | {own} | {saving(item)} | '
                         f'+{item["limit_pct"]:g}% | {saving(sensitivity["half"])} | {saving(sensitivity["double"])} |')
        lines.append("")
    lines += ["## Work by stage", "",
              "Open and inverse appear separately below. Setup is work that can be shared across pixels. "
              "The JSON includes the operation counts and both sensitivity scenarios for each stage.", ""]
    for code, paths in data["costs"].items():
        lines += [f"<details><summary>{code}</summary>", "",
                  "| Direction | Stage | Operations | CPU | GPU | CPU setup | GPU setup |", "|---|---|---:|---:|---:|---:|---:|"]
        for path in ("display", "open", "inverse"):
            trace = paths[path]
            for name, stage in [*trace["stages"].items(), ("Total", trace)]:
                lines.append(f'| {path} | {name} | {stage["operations"]} | {stage["cpu"]:g} | {stage["gpu"]:g} | '
                             f'{stage["setup"]["cpu"]:g} | {stage["setup"]["gpu"]:g} |')
        lines += ["", "</details>", ""]
    return lines


def markdown(data):
    rows = data["ranking"]
    by_code = {row["code"]: row for row in rows}
    lines = [
        "# Six-hue Warp quality and cost", "",
        "P uses the 26-photo weights and U gives all eligible pixels equal weight. Each column shows "
        "training → scoring. Changes in mean squared modCAM16 UCS ΔE compare each grade against `split` "
        "(`TDBLHUCSE`) with the same training and scoring weights. Lower is better. Joint averages "
        "P→P and U→U across all nine equally weighted grades.", "",
        "## Pareto frontiers on the 256 holdout", "",
        "All four views use the same joint loss. Display estimates one forward Grade. Open sums a forward "
        "and an inverse Grade. A model must pass all numerical checks and stay within +5% on every matched "
        "grade in both objectives. Only savings strictly above 20% in that view raise its limit to +10%. "
        "A frontier model has no eligible competitor that improves cost or loss while matching or improving "
        "the other. Cross-weight scores are diagnostic.", "",
    ]
    if not by_code[REFERENCE]["passed"]:
        lines += ["**The reference `split` failed numerical checks.** It remains the denominator for the "
                  "comparisons and is excluded from the frontiers.", ""]
    lines += ["| View | Model | Joint | Worst matched | Cost | Saved vs split | Limit | All four pass |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for view, codes in data["pareto"].items():
        if not codes:
            lines.append(f"| {view} | None eligible | — | — | — | — | — | — |")
        for code in codes:
            row = by_code[code]
            h, v = row["holdout"], row["views"][view]
            lines.append(f'| {view} | `{code}` | {h["joint_change_pct"]:+.2f}% | '
                         f'{h["worst_diagonal_grade_pct"]:+.2f}% | {v["cost"]:g} | {v["savings_pct"]:+.2f}% | '
                         f'+{v["limit_pct"]:g}% | {"yes" if v["robust"] else "no"} |')
    if data["refined"]:
        lines += ["", "## Independent 512 chart", "", "Settings, rank, eligibility and frontier membership "
                  "were frozen before scoring this chart.", "", *_quality(rows, "validation")]
        lines += _regions(data)
    else:
        lines += ["", "## Models for refinement", "", "Keep all seven parents. For each of the five Warp "
                  "families pick the best remaining design by joint, photo, uniform and finally mean "
                  "percentage savings over the four views. Prefer eligibility in any view, then numerical "
                  "success, then fewer failed fits.", "",
                  "| Family | Joint | Photo | Uniform | Savings |", "|---|---|---|---|---|"]
        for family in FAMILIES:
            picks = [f"`{k}`" for k in data["next"] if data["designs"][k]["parent"] == family]
            lines.append(f'| `{family}` | {" | ".join(picks)} |')
    lines += ["", "## 256 holdout in joint order", "", *_quality(rows, "holdout"),
              "", "## 256 training", "", *_quality(rows, "fit"), "",
              "## Alternatives relative to their own family parent", "",
              "Each change uses the parent of the same family as denominator for that grade. "
              "The global frontiers always compare against `split`.", "",
              "### 256 holdout", "", *_quality(rows, "holdout", parent=True)]
    if data["refined"]:
        lines += ["", "### Independent 512 chart", "", *_quality(rows, "validation", parent=True)]
    lines += ["", "## Model definitions", "", "Linear comes first and display Output comes last. "
              "D, H and E are Density, Hue and Exposure. X combines Density and Hue. T includes Tone "
              "and Follow. B is Black Level, N is Toning and L/U split its lower and upper anchors. "
              "S and C are Saturation and Compression. A applies S then C.", "",
              "Split separates the two Toning passes around Hue. Together applies both before Hue. "
              "Exact changes Tone to a rational spline with adjustable tangents. Hybrid uses the F9 "
              "curves, including that spline, in each Toning order. F9 keeps its own order. "
              "The Warp column lists Exposure interpolation, EV limit, Density interpolation, midpoint "
              "shape and midpoint gain rule in that order.", "",
              "| Model | Parent | Order | XYZ / display controls | Checks | Warp |",
              "|---|---|---|---:|---|---|"]
    for code, design in data["designs"].items():
        counts = design["controls"]
        label = design["label"].removeprefix(code + " ").replace("|", "\\|")
        status = "passed" if by_code[code]["passed"] else "failed"
        lines.append(f'| `{code}` | {design["parent"] or "—"} | `{design["order"]}` | '
                     f'{counts["xyz"]} / {counts["aces"]} | {status} | {label} |')
    lines += ["", *(line.replace("| Order |", "| Model |").replace("All orders passed", "All models passed")
                     for line in paired._failure_table(data)), "", *_cost_tables(data)]
    return "\n".join(lines)
