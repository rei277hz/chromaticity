"""Report the jointly placed B26 Precision layout against matched A02_1000 replays."""
import argparse
import json
from math import inf, isfinite
from pathlib import Path
from statistics import fmean

from .b26_search import BASELINE, BUDGET, COLUMNS, GRADES, SPLITS, measure


def aggregate(rows):
    """Give every grade one vote, independently of its baseline error and sample count."""
    return dict(count=len(rows),
                mean={k: fmean(r["delta"][k] for r in rows) for k in COLUMNS},
                wins={k: sum(r["delta"][k] < 0. for r in rows) for k in COLUMNS})


def compare(opened, display, references):
    placement = opened["placement"]
    if (placement["variant"] != "precision" or display["baseline"] != BASELINE
            or references[0]["name"] != BASELINE):
        raise ValueError("Expected B26 Precision and A02_1000")
    if not placement["next"]:
        if not (placement["blocked"] and opened.get("skipped") and display["skipped"]):
            raise ValueError("Inconsistent placement rejection")
        return dict(skipped=True, placement=placement, baseline=BASELINE)
    entry, = placement["next"]
    if (placement["blocked"] or opened.get("skipped") or display["skipped"]
            or opened["budget"] != BUDGET or display["budget"] != BUDGET
            or entry["inputs"] != placement["inputs"] or opened["design"] != display["design"]
            or opened["design"] != dict(entry["design"], law="precision")):
        raise ValueError("Changed B26 placement or fitting budget")

    # The XYZ replay stores 512 provenance on each row. Normalize this to
    # the same training and validation fields as the ACES replay.
    base = references[0]
    delta = measure(opened, base)["delta"]
    xyz = []
    for name, train in zip(GRADES, opened["inputs"], strict=True):
        row = opened["grades"][name]
        xyz.append(dict(row, inputs=train, validation_inputs=row["inputs"], delta=delta[name],
                        a02={k: base["grades"][name][k] for k in COLUMNS}))
    aces = display["grades"]
    rows = xyz + aces
    training = {info["grade"]: info for info in placement["inputs"]}
    if (len(aces) != 7 or len(training) != 9 or len(placement["inputs"]) != 9
            or {r["grade"] for r in rows} != set(training) or any(r["mode"] != "aces" for r in aces)):
        raise ValueError("Expected the same nine distinct training and evaluation grades")
    train_chart = xyz[0]["inputs"]["chart_sha256"]
    chart = xyz[0]["validation_inputs"]["chart_sha256"]
    for row in rows:
        train, test = row["inputs"], row["validation_inputs"]
        if (training[row["grade"]] != train or train_chart == chart or train["chart_sha256"] != train_chart
                or test["chart_sha256"] != chart
                or any((i["grade"], i["mode"], i["photo_count"], i["objective"]) !=
                       (row["grade"], row["mode"], 100, "photo") for i in (train, test))
                or any(i[k] != xyz[0]["inputs"][k] for i in (train, test)
                       for k in ("weights_sha256", "corpus_sha256", "recipe"))):
            raise ValueError("Unmatched training or validation inputs")
        if any(not 0. < row["a02"][k] < inf or row[k] < 0. or not isfinite(row["delta"][k])
               or row["delta"][k] != 100. * (row[k] / row["a02"][k] - 1.)
               for k in COLUMNS):
            raise ValueError("Inconsistent change against A02_1000")
    groups = dict(xyz=aggregate(xyz), aces=aggregate(aces), all=aggregate(rows))
    return dict(skipped=False, baseline=BASELINE, budget=BUDGET, design=opened["design"], placement=placement,
                open_audit=opened["audit"], display_audit=display["audit"], grades=rows, groups=groups)


def summary(result):
    yield "# B26 Precision · Joint placement on nine grades"
    yield ""
    if result["skipped"]:
        yield "**No feasible placement.** No accuracy comparison was made."
        yield ""
        yield json.dumps(result["placement"]["blocked"], sort_keys=True)
        return
    overall = result["groups"]["all"]
    both = sum(all(row["delta"][k] < 0. for k in SPLITS) for row in result["grades"])
    yield (f'Across all nine grades, mean photographic error changed by '
           f'**{overall["mean"]["holdout"]:+.2f}%** on holdout and '
           f'**{overall["mean"]["validation"]:+.2f}%** on the 512 chart relative to A02_1000. '
           f'B26 scored lower on both charts for **{both} of 9** grades.')
    yield ""
    yield ("The two Open XYZ and seven ACES display grades share 14 continuous landmarks. "
           "Each grade used four fresh starts of up to 200 steps. Training selected the layout "
           "and settings. Scores exclude travel penalties. Prior design exploration used both charts.")
    yield ""
    yield ("Negative changes mean lower UCS MSE than A02_1000. Means give each grade equal weight. "
           "Wins count strictly lower errors. The primary comparison uses the 100-scene photographic profile.")
    for prefix, title in (("", "Photographic"), ("uniform_", "Uniform")):
        yield ""
        yield "## " + title
        yield ""
        yield "| Grade | A02 holdout | B26 holdout | Change | A02 512 | B26 512 | Change |"
        yield "|---|---:|---:|---:|---:|---:|---:|"
        keys = [prefix + split for split in SPLITS]
        for row in result["grades"]:
            scores = " | ".join(f'{row["a02"][k]:.5f} | {row[k]:.5f} | {row["delta"][k]:+.2f}%' for k in keys)
            yield f'| {row["grade"]} | {scores} |'
        yield ""
        yield "| Group | Holdout mean | Wins | 512 mean | Wins |"
        yield "|---|---:|---:|---:|---:|"
        for key, label in (("xyz", "Open XYZ"), ("aces", "ACES"), ("all", "All nine")):
            group = result["groups"][key]
            cells = " | ".join(f'{group["mean"][k]:+.2f}% | {group["wins"][k]}/{group["count"]}' for k in keys)
            yield f"| {label} | {cells} |"
    yield ""
    yield "## Placement and control checks"
    yield ""
    chosen, = result["placement"]["next"]
    yield (f'Placement start {chosen["seed"]} reached a regional peak curvature of '
           f'{result["open_audit"]["regional"]["peak_curvature"]:.3f} against a limit of 15. '
           'Inverse checks cover the Grade alone. Only the ACES fits use Output.')
    yield ""
    yield "| Group | Inverse failures | Grade endpoints | Grade blocked | Grade near limit | Output endpoints |"
    yield "|---|---:|---:|---:|---:|---:|"
    audits = (("Open XYZ", result["open_audit"]), ("ACES", result["display_audit"]))
    for label, audit in audits:
        yield (f'| {label} | {audit["roundtrip_failures"]} | {audit["grade_endpoints"]} | '
               f'{audit["grade_blocked"]} | {audit["grade_near"]} | {audit.get("output_endpoints", "—")} |')
    yield ""
    for label, audit in audits:
        for issue in audit["failures"]:
            yield f"- {label} · {issue}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("open", "display", "references", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    report = compare(*(json.loads(p.read_text()) for p in (args.open, args.display, args.references)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n".join(summary(report)) + "\n")


if __name__ == "__main__":
    main()
