"""Compare both display transforms using the same returns, masks and photo weights."""
import argparse
import json
from math import inf
from pathlib import Path

from .b26_nine import BASELINE, BUDGET, COLUMNS, GRADES, SPLITS, aggregate


VIEW = "opendrt-1.1.0-standard"
MODELS = {
    "a02_aces": "A02 ACES",
    "a02_open": "A02 OpenDRT",
    "b26_aces": "B26 ACES",
    "fixed": "B26 fixed",
    "retrained": "B26 retrained",
}
PAIRS = (
    ("a02_open", "a02_aces"), ("fixed", "b26_aces"), ("retrained", "b26_aces"),
    ("retrained", "fixed"), ("b26_aces", "a02_aces"), ("fixed", "a02_open"),
    ("retrained", "a02_open"),
)


def _rows(study):
    if (study["baseline"] != BASELINE or study["budget"] != BUDGET or study["design"]["law"] != "precision"
            or study["placement"]["blocked"] or len(study["grades"]) != 9):
        raise ValueError("Expected the nine-grade Precision study with the matched budget")
    rows = {r["grade"]: r for r in study["grades"]}
    if len(rows) != 9 or not set(GRADES).issubset(rows):
        raise ValueError("Missing or repeated grade")
    for name, row in rows.items():
        if row["mode"] != ("xyz" if name in GRADES else "aces"):
            raise ValueError("Changed scoring mode")
        if any(not 0. < scores[k] < inf for scores in (row, row["a02"]) for k in COLUMNS):
            raise ValueError("Expected finite positive MSE")
    return rows


def _check_host(row):
    if row["normalizer"] != row["a02_settings"]["normalizer"]:
        raise ValueError("Mismatched OpenDRT pilot")
    for scores, host in ((row, row["host"]), (row["a02"], row["a02_host"])):
        for k in COLUMNS:
            error = abs(host[k]["mse"] - scores[k]) / scores[k]
            if not (error <= .001 and 0. <= host[k]["relative_error"] <= .001):
                raise ValueError("OpenDRT host replay disagrees with fitted scores")
            yield error


def _comparison(scores, candidate, baseline):
    changes = {name: {k: 100. * (row[candidate][k] / row[baseline][k] - 1.) for k in COLUMNS}
               for name, row in scores.items()}
    groups = {}
    for key, names in (("display", [g for g in scores if g not in GRADES]), ("xyz", GRADES), ("all", scores)):
        grades = [dict(delta=changes[name]) for name in names]
        both = sum(all(g["delta"][k] < 0. for k in SPLITS) for g in grades)
        groups[key] = dict(aggregate(grades), both=both)
    return dict(candidate=candidate, baseline=baseline, delta=changes, groups=groups)


def compare(aces, fixed, retrained):
    if (fixed["view"] != VIEW or fixed["layout"] != "fixed" or aces["design"] != fixed["design"]
            or aces["placement"].get("view") is not None or fixed["placement"].get("view") is not None
            or retrained["view"] != VIEW or retrained["layout"] != "retrained"
            or retrained["placement"]["view"] != VIEW):
        raise ValueError("Changed display transform or fixed layout")
    old, locked = _rows(aces), _rows(fixed)
    new = None if retrained["skipped"] else _rows(retrained)
    if new is None and (not retrained["placement"]["blocked"] or retrained["placement"]["next"]):
        raise ValueError("Missing evaluation for feasible layout")
    if old.keys() != locked.keys() or (new is not None and old.keys() != new.keys()):
        raise ValueError("Changed grade set")
    scores, discrepancies = {}, []
    for name, ref in old.items():
        base = locked[name]
        if name in GRADES and any(base[k] != ref[k] for k in COLUMNS):
            raise ValueError("Changed frozen Open XYZ scores")
        for row in ([base, new[name]] if new is not None else [base]):
            if any(row[k] != ref[k] for k in ("inputs", "validation_inputs")):
                raise ValueError("Changed chart, target or photographic weights")
            if name in GRADES:
                if row["a02"] != ref["a02"]:
                    raise ValueError("Changed frozen Open XYZ scores")
            else:
                if any(row[k] != base[k] for k in ("a02", "a02_settings")):
                    raise ValueError("Changed A02_1000 OpenDRT reference")
                discrepancies.extend(_check_host(row))
        models = dict(a02_aces=ref["a02"], a02_open=base["a02"], b26_aces=ref, fixed=base)
        if new is not None:
            models["retrained"] = new[name]
        scores[name] = {label: {k: row[k] for k in COLUMNS} for label, row in models.items()}
    comparisons = {a + "_vs_" + b: _comparison(scores, a, b)
                   for a, b in PAIRS if new is not None or "retrained" not in (a, b)}
    return dict(view=VIEW, scores=scores, comparisons=comparisons, max_host_error=max(discrepancies),
                aces=aces, fixed=fixed, retrained=retrained)


def summary(report):
    yield "# B26 Precision and A02_1000 under OpenDRT v1.1.0"
    yield ""
    fixed = report["comparisons"]["fixed_vs_b26_aces"]["groups"]["display"]
    yield (f'With B26 landmarks held fixed, the switch to OpenDRT changed mean photographic error '
           f'by **{fixed["mean"]["holdout"]:+.2f}%** on holdout and **{fixed["mean"]["validation"]:+.2f}%** '
           f'on the 512 chart. OpenDRT scored lower on both charts for **{fixed["both"]} of 7** display grades.')
    yield ""
    yield ("The seven display grades compare ACES 2.0 with OpenDRT Standard at 100 nits in Rec.709. "
           "Both models use fresh per-grade fits under OpenDRT. B26 fixed uses the original nine-grade "
           "landmarks. B26 retrained fits them jointly with the two Open XYZ grades. Open XYZ bypasses "
           "both Output and the display transform.")
    yield ""
    if report["retrained"]["skipped"]:
        yield "**Retraining found no eligible layout.**"
        yield ""
        yield json.dumps(report["retrained"]["placement"]["blocked"], sort_keys=True)
        yield ""
    yield ("Each change is the mean of per-grade percentage changes in UCS MSE. Negative favors the first "
           "model. Wins require strictly lower error. The 100-scene photographic scores are primary. "
           "Uniform replay uses the same settings. Both evaluation charts informed prior design work.")
    comparisons = list(report["comparisons"].values())
    for group, title in (("display", "Seven display grades"), ("xyz", "Open XYZ"), ("all", "All nine grades")):
        yield ""
        yield "## " + title
        yield ""
        yield "| Comparison | Photo holdout | Wins | Photo 512 | Wins | Won both | Uniform holdout | Wins | Uniform 512 | Wins |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        for pair in comparisons:
            a, b = pair["candidate"], pair["baseline"]
            if group == "xyz" and (a, b) not in (("b26_aces", "a02_aces"), ("retrained", "fixed"),
                                                ("retrained", "a02_open")):
                continue
            stats = pair["groups"][group]
            cells = []
            for prefix in ("", "uniform_"):
                for split in SPLITS:
                    k = prefix + split
                    cells.extend([f'{stats["mean"][k]:+.2f}%', f'{stats["wins"][k]}/{stats["count"]}'])
                if not prefix:
                    cells.append(f'{stats["both"]}/{stats["count"]}')
            yield f'| {MODELS[a]} vs {MODELS[b]} | ' + " | ".join(cells) + " |"
    yield ""
    yield "## Effect of switching from ACES to OpenDRT"
    yield ""
    yield "Each cell gives the photographic change on holdout and on the 512 chart, in that order."
    yield ""
    view_pairs = [pair for pair in comparisons if pair["baseline"].endswith("_aces")
                  and pair["candidate"] in ("a02_open", "fixed", "retrained")]
    yield "| Display grade | " + " | ".join(MODELS[pair["candidate"]] for pair in view_pairs) + " |"
    yield "|---|" + "---:|" * len(view_pairs)
    for grade in report["scores"]:
        if grade not in GRADES:
            cells = [" / ".join(f'{pair["delta"][grade][k]:+.2f}%' for k in SPLITS) for pair in view_pairs]
            yield f"| {grade} | " + " | ".join(cells) + " |"
    models = list(next(iter(report["scores"].values())))
    for prefix, title in (("", "Photographic"), ("uniform_", "Uniform")):
        yield ""
        yield f"## {title} UCS MSE"
        yield ""
        yield "| Grade | Chart | " + " | ".join(MODELS[key] for key in models) + " |"
        yield "|---|---|" + "---:|" * len(models)
        for grade, row in report["scores"].items():
            for split, label in zip(SPLITS, ("Holdout", "512"), strict=True):
                values = " | ".join(f"{row[key][prefix + split]:.5f}" for key in models)
                yield f"| {grade} | {label} | {values} |"
    yield ""
    yield "## Fit budget and checks"
    yield ""
    yield ("Training chose the layout and the settings. Each placement start had up to 100 steps and each "
           "Grade start had up to 200. The scores exclude travel penalties.")
    yield ""
    yield "| Display fit | Grade starts at step limit | Placement seed | Peak curvature (limit 15) |"
    yield "|---|---:|---:|---:|"
    for key, label in MODELS.items():
        if key == "a02_aces":
            continue
        study = report[{"a02_open": "fixed", "b26_aces": "aces"}.get(key, key)]
        if study["skipped"]:
            continue
        rows = [row for row in study["grades"] if row["mode"] == "aces"]
        if key == "a02_open":
            rows = [row["a02_settings"] for row in rows]
        steps = [trial["iterations"] for row in rows for trial in row["trials"]]
        chosen, = study["placement"]["next"]
        seed, peak = ("—", "—") if key == "a02_open" else (chosen["seed"], f'{max(chosen["curvature"]):.3f}')
        yield f'| {label} | {steps.count(BUDGET[1])}/{len(steps)} | {seed} | {peak} |'
    yield ""
    yield (f'The largest relative MSE difference between the release DCTL on the CPU and the fitter was '
           f'{100. * report["max_host_error"]:.6f}% across both models and all splits. The limit was 0.1%. '
           "Inverse checks cover the Grade alone.")
    yield ""
    yield "| Layout | Group | Inverse failures | Grade endpoints | Blocked | Near limit | Output endpoints | Output near |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    notes = []
    for key, label in (("aces", "ACES"), ("fixed", "OpenDRT fixed"), ("retrained", "OpenDRT retrained")):
        study = report[key]
        if study["skipped"]:
            continue
        for field, group in (("open_audit", "XYZ"), ("display_audit", "Display")):
            audit = study[field]
            yield (f'| {label} | {group} | {audit["roundtrip_failures"]} | {audit["grade_endpoints"]} | '
                   f'{audit["grade_blocked"]} | {audit["grade_near"]} | {audit.get("output_endpoints", "—")} | '
                   f'{audit.get("output_near", "—")} |')
            notes.extend(f"- {label}, {group} · {issue}" for issue in audit["failures"])
        hits = {}
        for grade in study["display_audit"]["grades"]:
            for name, control in grade["travel"].items():
                if control["scope"] == "output" and control["status"] == "endpoint":
                    side = "minimum" if control["room"][0] < control["room"][1] else "maximum"
                    limit = name.removeprefix("compression_").title() + " " + side
                    hits[limit] = hits.get(limit, 0) + 1
        if hits:
            notes.append(f"- {label} · " + ", ".join(f"{limit} × {n}" for limit, n in sorted(hits.items())))
    yield ""
    yield from notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("aces", "fixed", "retrained", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = compare(*(json.loads(path.read_text()) for path in (args.aces, args.fixed, args.retrained)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n")


if __name__ == "__main__":
    main()
