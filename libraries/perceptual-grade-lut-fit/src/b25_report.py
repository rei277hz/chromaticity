"""Apply the B25 acceptance rule before opening any independent replay."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from . import alt_order_run as run, b25_grid as grid, b25_layout as layout, b25_model as model, control_toning
from .a02_highlights import A02_1000, CODE as A02_CODE


BASELINE, CONTINUOUS = "A02_1000", "Continuous"
RETAINED = "B22 Original"


def change(value, baseline):
    if not np.isfinite([value, baseline]).all() or value < 0. or baseline <= 0.:
        raise ValueError("Invalid replay loss")
    return 100. * (value / baseline - 1.)


def compare(row, ref):
    pairs = {}
    for a, b in zip(row["grades"], ref["grades"], strict=True):
        if (a["grade"], a["mode"], a["normalizer"]) != (b["grade"], b["mode"], b["normalizer"]):
            raise ValueError("Changed order, grading mode or pilot")
        pairs[a["grade"]] = {k: change(a[k], b[k]) for k in ("fit", "holdout", "uniform_holdout")}
    worst = max(pairs, key=lambda k: pairs[k]["holdout"])
    return dict(pairs=pairs, worst_grade=worst, worst=pairs[worst]["holdout"],
                **{k: fmean(p[k] for p in pairs.values()) for k in ("fit", "holdout", "uniform_holdout")})


def instability(rows):
    """Drop each winning start in turn, keeping the other training results fixed."""
    changes = []
    for i in range(4):
        deltas = []
        for r in rows:
            if i != r["start"]:
                deltas.append(0.)
                continue
            second = min((t for t in r["trials"] if t["start"] != i), key=lambda t: t["objective"])
            deltas.append(change(second["holdout"], r["holdout"]))
        changes.append(dict(omit=i, mean=fmean(deltas), worst=max(deltas)))
    return changes


def failures(row):
    issues = list(row["audit"]["failures"])
    metrics = row["against"][BASELINE]
    if metrics["holdout"] > 5. + 1.e-12:
        issues.append(f"mean holdout vs {BASELINE}")
    if metrics["worst"] > 20. + 1.e-12:
        issues.append(f"worst grade vs {BASELINE}")
    return issues


def rank(models):
    def score(k):
        return models[k]["against"][BASELINE]["holdout"]

    def preference(k):
        p = models[k]["selection"]
        return len(p["fine"]), -len(p["special"]), score(k), k

    def nearest(k):
        m = models[k]
        metrics = m["against"][BASELINE]
        excess = max(0., metrics["holdout"] - 5.) + max(0., metrics["worst"] - 20.)
        return len(m["audit"]["failures"]), excess, score(k), k

    eligible = [k for k in models if not models[k]["failures"]]
    if not eligible:
        return dict(selected=None, ranking=sorted(models, key=nearest))
    best = min(map(score, eligible))
    close = sorted((k for k in eligible if score(k) <= best + 1. + 1.e-12), key=preference)
    remaining = sorted(set(eligible) - set(close), key=lambda k: (score(k), k))
    rest = sorted(set(models) - set(eligible), key=nearest)
    return dict(selected=close[0], ranking=close + remaining + rest)


def coordinates(d):
    native = layout.Domain(d).base
    result = {}
    for i in layout.ACTIVE:
        v = float(native[i])
        item = dict(native=v)
        if i in layout.EV:
            nits = float(control_toning.nits(v))
            item.update(nits=nits, ev=float(np.log2(nits / grid.WHITE)))
        result[layout.NAMES[i]] = item
    return result


def decide(shortlist, replays, prefix):
    entries = shortlist["next"]
    if not 1 <= len(entries) <= 6:
        raise ValueError("Expected a nonempty rounded shortlist")
    rows = [r for r in replays if not r.get("unused")]
    if len(rows) != 2 + len(entries) or any(r["inputs"] != shortlist["inputs"] for r in rows):
        raise ValueError("Mismatched 256 replays")
    baseline, continuous = rows[:2]
    if (baseline["code"] != A02_CODE or baseline["design"] != A02_1000.fields()
            or continuous["design"] != shortlist["continuous"]):
        raise ValueError("Unexpected baseline or continuous B25 layout")
    models = {}
    for index, (entry, row) in enumerate(zip(entries, rows[2:], strict=True)):
        if (entry["design"] != row["design"] or not entry["legal"] or
                entry["design"] != layout.updated(model.design(), entry["v"]).fields()):
            raise ValueError("Rounded layout changed during replay")
        if any(m["design"] == entry["design"] for m in models.values()):
            raise ValueError("Duplicate rounded layout")
        row["selection"] = entry
        models[f"{prefix}-{index:03}"] = row
    for row in rows:
        row.update(against={BASELINE: compare(row, baseline)}, omit_start=instability(row["grades"]))
    for row in rows[1:]:
        row["coordinates"] = coordinates(model.Design.read(row["design"]))
    for row in models.values():
        row["failures"] = failures(row)
    return dict(inputs=shortlist["inputs"], references={BASELINE: baseline}, continuous=continuous,
                models=models, **rank(models))


def validate(decision, scores):
    rows = {**decision["references"], CONTINUOUS: decision["continuous"], **decision["models"]}
    valid = [v for v in scores if not v.get("unused")]
    for item, row in zip(valid, rows.values(), strict=True):
        if item["design"] != row["design"]:
            raise ValueError("Mismatched independent validation layout")
        for g in row["grades"]:
            g.update(item["grades"][g["grade"]])
    base = rows[BASELINE]
    for row in rows.values():
        metrics = row["against"][BASELINE]
        for k in ("validation", "uniform_validation"):
            for a, b in zip(row["grades"], base["grades"], strict=True):
                if a["inputs"] != b["inputs"]:
                    raise ValueError("Different independent chart returns")
                metrics["pairs"][a["grade"]][k] = change(a[k], b[k])
            metrics[k] = fmean(p[k] for p in metrics["pairs"].values())
    return rows


def selected(decision):
    code = decision["selected"]
    if code is None:
        return dict(selected=None, baseline=BASELINE, retained=RETAINED,
                    failures={k: v["failures"] for k, v in decision["models"].items()})
    row = decision["models"][code]
    return dict(selected=code, baseline=BASELINE, model=model.design().key, grid=row["selection"]["grid"],
                coordinates=row["coordinates"], inputs=decision["inputs"], budget=row["budget"],
                grades={g["grade"]: dict(mode=g["mode"], controls=g["controls"], unit=g["unit"],
                                         training=g["fit"], holdout=g["holdout"], validation=g["validation"],
                                         validation_inputs=g["inputs"]) for g in row["grades"]})


def summary(decision, rows):
    winner = decision["selected"]
    yield "# B25 · T17 with B22 Original Output"
    yield ""
    if winner:
        yield f'**{winner} selected.** {rows[winner]["label"]}.'
    else:
        yield "**Retain B22 Original.** No rounded layout passed."
    yield ""
    yield ("Nine grades contributed equally to the relative changes in photographic mean squared ΔE. "
           "Lower is better. Each Grade used four matched starts of up to 200 steps. "
           "The uniform and independent results use frozen controls and have no role in selection.")
    yield ""
    yield f"## Compared with {BASELINE}"
    yield ""
    yield "| Layout | Training | Holdout | Worst grade | Uniform holdout | 512 | Uniform 512 |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for code, row in rows.items():
        a = row["against"][BASELINE]
        fields = ("fit", "holdout", "worst", "uniform_holdout", "validation", "uniform_validation")
        yield "| " + code + " | " + " | ".join(f"{a[k]:+.2f}%" for k in fields) + " |"
    yield ""
    yield "## Travel and shape"
    yield ""
    yield "| Layout | Grade stops | Blocked | Near | Output stops | Regional curvature | Median low Tone curvature | Median distinct Shadow response | Worst mean change omitting a start |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for code, row in rows.items():
        if code == BASELINE:
            continue
        a = row["audit"]
        yield (f'| {code} | {a["grade_endpoints"]} | {a["grade_blocked"]} | {a["grade_near"]} | '
               f'{a["output_endpoints"]} | {a["regional"]["peak_curvature"]:.3f} | '
               f'{a["tone"]["peak_curvature"]["median"]:.3f} | {a["tone"]["residual_share"]["median"]:.2%} | '
               f'{max(x["mean"] for x in row["omit_start"]):+.2f}% |')
    yield ""
    for k in decision["ranking"]:
        row = rows[k]
        result = ", ".join(row["failures"]) or "passed"
        yield f'- **{k}** ({row["label"]}) {result}.'
    yield ""
    code = winner or decision["ranking"][0]
    row = rows[code]
    yield f'## {code} · {"Frozen" if winner else "Closest rejected"} landmarks'
    yield ""
    yield "| Landmark | Continuous | Rounded | Equivalent nits | Lower tick | Upper tick |"
    yield "|---|---:|---:|---:|---:|---:|"
    yield from landmark_rows(row, rows[CONTINUOUS])
    yield ""
    yield "EV is relative to 203 nits. Black Level uses J_A. The other positions are normalized."
    yield ("The final two columns show changes in sampled training loss after a one-axis move at fixed source "
           "nits and Black lift. An asterisk marks a failed geometry check. A dash indicates no feasible move.")
    yield ""
    yield f"## {code} by grade"
    yield ""
    yield f"| Grade | {BASELINE} holdout | Rounded holdout | Change vs {BASELINE} | 512 vs {BASELINE} |"
    yield "|---|---:|---:|---:|---:|"
    for g, orig in zip(row["grades"], rows[BASELINE]["grades"], strict=True):
        key = g["grade"]
        paired = row["against"][BASELINE]["pairs"][key]
        yield (f'| {key} | {orig["holdout"]:.5f} | {g["holdout"]:.5f} | '
               f'{paired["holdout"]:+.2f}% | {paired["validation"]:+.2f}% |')


def landmark_rows(row, continuous):
    p = row["selection"]
    for key, point in row["coordinates"].items():
        def value(r):
            item = r["coordinates"][key]
            return f'{item["ev"]:+.5g} EV' if "ev" in item else f'{item["native"]:.5g}'

        def moves(direction):
            probe = p["neighbors"][key][direction]
            if probe["ratio"] is None:
                return "—"
            mark = "" if probe["legal"] else "*"
            return f'{change(probe["ratio"], p["ratio"]):+.2f}%{mark}'

        nits = f'{point["nits"]:.5g}' if "nits" in point else "—"
        yield (f'| {key} | {value(continuous)} | {value(row)} | {nits} | '
               f'{moves("lower")} | {moves("upper")} |')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("shortlist", "decision", "output-dir"):
        p.add_argument("--" + key, type=Path, required=key == "output-dir")
    p.add_argument("--row", type=Path, action="append", required=True)
    p.add_argument("--prefix")
    args = p.parse_args()
    records = [run.read(path) for path in args.row]
    if args.decision:
        report = run.read(args.decision)
        rows = validate(report, records)
        run.save(args.output_dir, selected(report), "selected.json")
        (args.output_dir / "summary.md").write_text("\n".join(summary(report, rows)) + "\n")
    else:
        report = decide(run.read(args.shortlist), records, args.prefix)
    run.save(args.output_dir, report)


if __name__ == "__main__":
    main()
