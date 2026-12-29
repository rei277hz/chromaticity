"""Select rounded B26 Precision landmarks on 256, then report frozen 512 scores."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import alt_order_run as run, b25_layout as layout, b25_report as prior, b26_place as place, b26_round
from .b25_report import BASELINE, CONTINUOUS, change
from .b26_display import PROFILE
from .b26_round_fit import BUDGET, candidate
from .b26_view import VIEW


TRAIN = ("fit", "holdout", "uniform_fit", "uniform_holdout")
TEST = ("validation", "uniform_validation")
MEAN_LIMIT, WORST_LIMIT, TIE = 2., 10., 1.


def failures(row):
    issues = list(row["audit"]["failures"])
    metrics = row["against"][CONTINUOUS]
    if metrics["holdout"] > MEAN_LIMIT + 1.e-12:
        issues.append("mean photographic holdout vs continuous")
    if metrics["worst"] > WORST_LIMIT + 1.e-12:
        issues.append("worst photographic holdout vs continuous")
    return issues


def rank(models):
    """Keep failed candidates ordered for a possible separate refinement pass."""
    def score(k):
        return models[k]["against"][CONTINUOUS]["holdout"]

    def preference(k):
        row = models[k]
        p = row["selection"]
        return row["audit"]["output_endpoints"], len(p["fine"]), -len(p["special"]), score(k), k

    def nearest(k):
        row = models[k]
        worst = row["against"][CONTINUOUS]["worst"]
        excess = max(0., score(k) - MEAN_LIMIT) + max(0., worst - WORST_LIMIT)
        return len(row["audit"]["failures"]), excess, score(k), k

    eligible = {k for k, row in models.items() if not row["failures"]}
    rejected = sorted(models.keys() - eligible, key=nearest)
    if not eligible:
        return dict(selected=None, ranking=rejected)
    best = min(map(score, eligible))
    close = sorted((k for k in eligible if score(k) <= best + TIE + 1.e-12), key=preference)
    remaining = sorted(eligible.difference(close), key=lambda k: (score(k), k))
    return dict(selected=close[0], ranking=close + remaining + rejected)


def compare(row, ref, metrics):
    """Average per-grade changes, preserving individual scores and group sizes."""
    pairs = {}
    for a, b in zip(row["grades"], ref["grades"], strict=True):
        if (a["grade"], a["mode"], a["normalizer"]) != (b["grade"], b["mode"], b["normalizer"]):
            raise ValueError("Changed order, grading mode or pilot")
        pairs[a["grade"]] = {k: change(a[k], b[k]) for k in metrics}
    groups = {}
    for key, mode in (("xyz", "xyz"), ("display", "aces"), ("all", None)):
        values = {g["grade"]: pairs[g["grade"]] for g in row["grades"] if not mode or g["mode"] == mode}
        worst = max(values, key=lambda name: values[name]["holdout"])
        groups[key] = dict(count=len(values), worst_grade=worst, worst=values[worst]["holdout"],
                           mean={k: fmean(p[k] for p in values.values()) for k in metrics},
                           wins={k: sum(p[k] < 0. for p in values.values()) for k in metrics})
    all_grades = groups["all"]
    return dict(pairs=pairs, groups=groups, worst_grade=all_grades["worst_grade"],
                worst=all_grades["worst"], **all_grades["mean"])


def _host(mode, scores, key, metrics):
    host = scores[key]
    if mode == "xyz":
        if host:
            raise ValueError("Open XYZ bypasses the display host")
        return 0.
    if set(host) != set(metrics):
        raise ValueError("Missing OpenDRT host scores")
    errors = []
    for k in metrics:
        error = abs(scores[k] - host[k]["mse"])
        if not (error <= .001 * scores[k] and 0. <= host[k]["relative_error"] <= .001):
            raise ValueError("OpenDRT host replay disagrees with the fit")
        errors.append(error / scores[k] if scores[k] else 0.)
    return max(errors)


def _audit(row):
    """Tie the travel counts used for selection to the controls that were scored."""
    audit = row["audit"]
    counts, hits = Counter(), Counter()
    for g, checks in zip(row["grades"], audit["grades"], strict=True):
        controls = g["controls"]
        if (checks["grade"] != g["grade"] or checks["mode"] != g["mode"]
                or checks["grade_controls"] != controls["grade"] or checks["output"] != controls["output"]
                or (controls["output"] is None) != (g["mode"] == "xyz")):
            raise ValueError("Audit does not match frozen Grade or Output")
        travel = checks["travel"]
        if set(travel) != controls["grade"].keys() | (controls["output"] or {}).keys():
            raise ValueError("Incomplete travel audit")
        for name, item in travel.items():
            scope = "grade" if name in controls["grade"] else "output"
            status = item["status"]
            if (item["scope"] != scope or item["value"] != controls[scope][name]
                    or status not in ("inactive", "default", "endpoint", "blocked", "near", "interior")):
                raise ValueError("Travel status does not match control")
            counts[scope + "_" + ("endpoints" if status == "endpoint" else status)] += 1
            if scope == "output" and status == "endpoint":
                low, high = item["room"]
                hits[name + (" min" if low < high else " max")] += 1
    for scope in ("grade", "output"):
        for kind in ("endpoints", "blocked", "near"):
            key = scope + "_" + kind
            if counts[key] != audit[key]:
                raise ValueError("Travel counts disagree with physical controls")
    if (sum(g["roundtrip"]["failures"] for g in audit["grades"]) != audit["roundtrip_failures"]
            or not audit["failures"] and (audit["grade_endpoints"] or audit["grade_blocked"]
                                          or audit["roundtrip_failures"]
                                          or audit["regional"]["peak_curvature"] > place.CAP + 1.e-12)):
        raise ValueError("Incomplete B26 audit verdict")
    return dict(hits)


def _starts(grades):
    for g in grades:
        if ([t["start"] for t in g["trials"]] != list(range(BUDGET[0]))
                or any(not 0 <= t["iterations"] <= BUDGET[1] for t in g["trials"])):
            raise ValueError("Changed Grade start budget")
    for i, omission in enumerate(prior.instability(grades)):
        trials = [g["trials"][i] for g in grades]
        yield dict(omission, selected=sum(g["start"] == i for g in grades),
                   at_limit=sum(t["iterations"] == BUDGET[1] for t in trials),
                   stops=dict(Counter(t["stop"] for t in trials)))


def _used(records, n):
    if (len(records) < n or any(r.get("unused") for r in records[:n])
            or any(not r.get("unused") for r in records[n:])):
        raise ValueError("Missing or unexpected replay")
    return records[:n]


def decide(shortlist, placement, replays, prefix):
    inputs = shortlist["inputs"]
    pairs = tuple((r["grade"], r["mode"]) for r in inputs)
    place.check_grades(pairs, all_grades=True)
    entries = shortlist["next"]
    if (shortlist["view"] != VIEW or not 1 <= len(entries) <= 6
            or any(r["photo_count"] != 100 or r["objective"] != "photo"
                   or any(r[k] != inputs[0][k] for k in (*PROFILE, "chart_sha256")) for r in inputs)):
        raise ValueError("Mismatched B26 placement, view or profile")
    base, seed = b26_round.placement(placement, inputs)
    if base.fields() != shortlist["continuous"] or seed["expanded"] != shortlist["expanded"]:
        raise ValueError("Changed continuous placement")
    rows = _used(replays, 2 + len(entries))
    baseline, continuous = rows[:2]
    models = {}
    expected = [("a02", prior.A02_1000), ("continuous", base)]
    expected.extend(("rounded", candidate("rounded", shortlist, i)) for i in range(len(entries)))
    for index, (row, (model, d)) in enumerate(zip(rows, expected, strict=True)):
        if (row["view"] != VIEW or row["model"] != model or row["inputs"] != inputs
                or row["design"] != d.fields() or row["code"] != (prior.A02_CODE if index == 0 else d.key)
                or tuple(row["budget"]) != BUDGET
                or tuple((g["grade"], g["mode"]) for g in row["grades"]) != pairs):
            raise ValueError("Mismatched 256 replay model, inputs, view or budget")
        if index >= 2:
            entry = entries[index - 2]
            if (layout.updated(base, entry["v"]).fields() != row["design"]
                    or any(m["design"] == row["design"] for m in models.values())):
                raise ValueError("Changed or duplicate rounded layout")
            row["selection"] = entry
            models[f"{prefix}-{index - 2:03}"] = row
        row["max_host_error"] = max(_host(g["mode"], g, "host", TRAIN) for g in row["grades"])
        row["omit_start"] = list(_starts(row["grades"]))
        if index:
            row["output_hits"] = _audit(row)
            row["coordinates"] = prior.coordinates(d)
        row["against"] = {BASELINE: compare(row, baseline, TRAIN), CONTINUOUS: compare(row, continuous, TRAIN)}
        if index >= 2:
            row["failures"] = failures(row)
    return dict(view=VIEW, inputs=inputs, placement=placement, references={BASELINE: baseline},
                continuous=continuous, models=models, **rank(models))


def validate(decision, scores):
    """Only correctness failures can veto export. Never replace the 256 winner."""
    rows = {**decision["references"], CONTINUOUS: decision["continuous"], **decision["models"]}
    if decision["view"] != VIEW:
        raise ValueError("Changed display view")
    external = {}
    for (code, row), item in zip(rows.items(), _used(scores, len(rows)), strict=True):
        if (item["design"] != row["design"] or item["view"] != VIEW
                or set(item["grades"]) != {g["grade"] for g in row["grades"]}):
            raise ValueError("Changed 512 layout, view or grade set")
        failed = []
        for g, info in zip(row["grades"], decision["inputs"], strict=True):
            name = g["grade"]
            score = item["grades"][name]
            meta = score["inputs"]
            if (meta != external.setdefault(name, meta) or meta["chart_sha256"] == info["chart_sha256"]
                    or any(meta[k] != info[k] for k in (*PROFILE, "grade", "mode", "objective"))):
                raise ValueError("Mismatched 512 inputs")
            error = _host(g["mode"], score, "validation_host", TEST)
            row["max_host_error"] = max(row["max_host_error"], error)
            g.update({k: score[k] for k in (*TEST, "inputs", "validation_host")})
            if code != BASELINE:
                g["roundtrip"] = score["roundtrip"]
                if g["roundtrip"]["failures"] or g["roundtrip"]["max_ratio"] > 1.:
                    failed.append(name)
        row["validation_inverse_failures"] = failed
    if len({meta["chart_sha256"] for meta in external.values()}) != 1:
        raise ValueError("Mixed 512 charts")
    for row in rows.values():
        for ref in (BASELINE, CONTINUOUS):
            row["against"][ref] = compare(row, rows[ref], TRAIN + TEST)
    winner = decision["selected"]
    decision["export_blocked"] = None
    if winner is None:
        decision["export_blocked"] = "No rounded layout passed the 256 checks."
    elif rows[winner]["validation_inverse_failures"]:
        names = ", ".join(rows[winner]["validation_inverse_failures"])
        decision["export_blocked"] = f"{winner} failed the signed 512 inverse check on {names}."
    return rows


def selected(decision):
    if decision["export_blocked"]:
        return dict(selected=None, baseline=BASELINE, view=VIEW, winner_256=decision["selected"],
                    reason=decision["export_blocked"],
                    failures={k: v["failures"] for k, v in decision["models"].items()})
    row = decision["models"][decision["selected"]]
    result = prior.selected(decision)
    result.update(model=row["code"], design=row["design"], view=VIEW)
    return result


def summary(decision, rows):
    winner = decision["selected"]
    yield "# B26 Precision · OpenDRT v1.1.0 landmark rounding"
    yield ""
    if decision["export_blocked"]:
        yield f'**Export blocked.** {decision["export_blocked"]}'
    else:
        yield f'**{winner} selected.** {rows[winner]["label"]}.'
    yield ""
    yield ("The 256 photographic holdout allows at most +2% mean and +10% worst grade against continuous "
           "B26. Within one percentage point of the best passing mean, prefer fewer active Output endpoints, "
           "fewer fine ticks, more exact photographic anchors, lower mean error, then layout code. "
           "Uniform and 512 errors are descriptive. A failed signed 512 inverse blocks export without reselection.")
    yield ""
    yield ("Each percentage is a change in UCS MSE, averaged with equal weight per grade. Negative favors "
           "the candidate. All layouts use the same 100-scene photographic profile. The seven display grades "
           "use OpenDRT Standard at 100 nits in Rec.709. Both Open XYZ grades bypass Output and the view. "
           "Both charts informed earlier design work.")
    yield ""
    yield "## Decision in preference order"
    yield ""
    yield "| Layout | Candidate | Mean | Worst | Worst grade | Output hits | Fine | Exact | 256 checks |"
    yield "|---|---|---:|---:|---|---:|---:|---:|---|"
    for code in decision["ranking"]:
        row = rows[code]
        p, m = row["selection"], row["against"][CONTINUOUS]
        result = ", ".join(row["failures"]) or "passed"
        yield (f'| {code} | {p["label"]} | {m["holdout"]:+.2f}% | {m["worst"]:+.2f}% | {m["worst_grade"]} | '
               f'{row["audit"]["output_endpoints"]} | {len(p["fine"])} | {len(p["special"])} | {result} |')

    for ref in (CONTINUOUS, BASELINE):
        yield ""
        yield "## Changes against " + ref
        yield ""
        yield "| Group | Layout | Photo fit | Photo holdout | Wins | Photo 512 | Wins | Uniform holdout | Uniform 512 |"
        yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
        for group, title in (("all", "All"), ("xyz", "Open XYZ"), ("display", "Display")):
            for code, row in rows.items():
                if code == ref or code == BASELINE:
                    continue
                stats = row["against"][ref]["groups"][group]
                m, wins, n = stats["mean"], stats["wins"], stats["count"]
                yield (f'| {title} | {code} | {m["fit"]:+.2f}% | {m["holdout"]:+.2f}% | {wins["holdout"]}/{n} | '
                       f'{m["validation"]:+.2f}% | {wins["validation"]}/{n} | '
                       f'{m["uniform_holdout"]:+.2f}% | {m["uniform_validation"]:+.2f}% |')

    code = winner or decision["ranking"][0]
    focus = rows[code]
    yield ""
    yield f'## {code} · {"256 winner" if winner else "Closest rejected layout"}'
    yield ""
    yield "| Landmark | Continuous | Rounded | Equivalent nits | Lower tick | Upper tick |"
    yield "|---|---:|---:|---:|---:|---:|"
    yield from prior.landmark_rows(focus, rows[CONTINUOUS])
    yield ""
    yield ("EV is relative to 203 nits. Black Level uses J_A. The remaining positions are normalized. "
           "The last two columns are one-axis probes of sampled training loss with source nits and Black lift "
           "held fixed. A dash means no eligible move.")
    yield ""
    yield f"## {code} by grade"
    yield ""
    yield "| Grade | Photo chart | A02_1000 | Continuous | Rounded | vs A02_1000 | vs Continuous |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for a, b, g in zip(rows[BASELINE]["grades"], rows[CONTINUOUS]["grades"], focus["grades"], strict=True):
        name = g["grade"]
        for key, chart in (("holdout", "Holdout"), ("validation", "512")):
            yield (f'| {name} | {chart} | {a[key]:.6g} | {b[key]:.6g} | {g[key]:.6g} | '
                   f'{change(g[key], a[key]):+.2f}% | {change(g[key], b[key]):+.2f}% |')

    yield ""
    yield "## Physical travel, geometry and signed inverse"
    yield ""
    yield ("Hits exclude inactive controls and defaults. Near means at most 5% of travel remains on one side. "
           "Inverse checks cover the open Grade alone. The 512 column lists grades with any failed pixel.")
    yield ""
    yield "| Layout | Grade hits | Blocked | Near | Output hits | Near | Peak regional curvature | 256 failed pixels | 512 failures |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---|"
    notes = []
    for label, row in rows.items():
        if label == BASELINE:
            continue
        a = row["audit"]
        failed = ", ".join(row["validation_inverse_failures"]) or "none"
        yield (f'| {label} | {a["grade_endpoints"]} | {a["grade_blocked"]} | {a["grade_near"]} | '
               f'{a["output_endpoints"]} | {a["output_near"]} | {a["regional"]["peak_curvature"]:.3f} | '
               f'{a["roundtrip_failures"]} | {failed} |')
        if row["output_hits"]:
            hits = ", ".join(f"{name} × {n}" for name, n in sorted(row["output_hits"].items()))
            notes.append(f"- {label} · {hits}")
    yield ""
    yield from notes
    yield ""
    error = max(row["max_host_error"] for row in rows.values())
    yield f"The largest relative MSE difference from the CPU OpenDRT host was {error:.6%}. The limit was 0.1%."
    yield ""
    yield "## Continuous placement"
    yield ""
    placed, = decision["placement"]["next"]
    expanded = ", ".join(placed["expanded"]) or "none"
    yield (f'Seed {placed["seed"]} supplied the continuous landmarks. Each seed had up to {place.ROUND_STEPS} '
           f'steps. Expanded search bounds were {expanded}.')
    yield ""
    yield "| Seed | Objective | Steps | Converged | Stop |"
    yield "|---:|---:|---:|---|---|"
    for seed in decision["placement"]["seeds"]:
        p = seed["placement"]
        yield (f'| {seed["seed"]} | {seed["objective"]:.6g} | {p["iterations"]} | '
               f'{p["converged"]} | {p["stop"]} |')
    yield ""
    yield "## Grade starts and sensitivity"
    yield ""
    yield (f"Each grade used {BUDGET[0]} starts of up to {BUDGET[1]} steps. For each omitted start, "
           "the last two columns measure the change in photographic holdout when choosing the best remaining "
           "trial by training objective. No refit was performed.")
    yield ""
    yield "| Layout | Start | Chosen | At limit | Stop reasons | Mean if omitted | Worst if omitted |"
    yield "|---|---:|---:|---:|---|---:|---:|"
    for label, row in rows.items():
        for t in row["omit_start"]:
            stops = ", ".join(f"{reason} × {n}" for reason, n in sorted(t["stops"].items()))
            yield (f'| {label} | {t["omit"]} | {t["selected"]} | {t["at_limit"]} | {stops} | '
                   f'{t["mean"]:+.2f}% | {t["worst"]:+.2f}% |')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--shortlist", type=Path)
    group.add_argument("--decision", type=Path)
    p.add_argument("--placement", type=Path)
    p.add_argument("--prefix", choices=("B26", "B26R"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--row", type=Path, action="append", required=True)
    args = p.parse_args()
    records = [run.read(path) for path in args.row]
    if args.decision:
        report = run.read(args.decision)
        rows = validate(report, records)
        run.save(args.output_dir, selected(report), "selected.json")
        (args.output_dir / "summary.md").write_text("\n".join(summary(report, rows)) + "\n")
    else:
        if not args.placement or not args.prefix:
            p.error("Select rounded layouts with a placement and prefix")
        report = decide(run.read(args.shortlist), run.read(args.placement), records, args.prefix)
    run.save(args.output_dir, report)


if __name__ == "__main__":
    main()
