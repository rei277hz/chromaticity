"""Private diagnostics and complete-export analysis for the three-way blind studies."""
import argparse
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path

import numpy as np
from PIL import Image

from . import jmh_blind as blind, pg_hk as hk, pg_hk_edits, pg_hk_select as selection


MATCHUPS = tuple("/".join(pair) for pair in hk.PAIRS)


def sign_test(a, b):
    """Exact two-sided sign test among decisive votes. An empty test cannot reject."""
    n = a + b
    return min(1., 2. * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def holm(tests):
    adjusted = {}
    last = 0.
    for i, (name, p) in enumerate(sorted(tests.items(), key=lambda t: t[1])):
        last = max(last, min(1., (len(tests) - i) * p))
        adjusted[name] = last
    return adjusted


def detected(row):
    # Neither may mean two equally bad results. It provides no evidence
    # either way about visibility, so record it separately in every tally.
    return row["choice"] in ("A", "B", "Tie")


def tally(rows):
    decisions = [r for r in rows if r["choice"] in ("A", "B")]
    first = sum(r["choice"] == r["first"] for r in decisions)
    return dict(pairs=len(rows), photos=len({r["source"] for r in rows}),
                votes=blind.tally(rows)["votes"], detected=sum(map(detected, rows)),
                sides=Counter(r["choice"] for r in decisions), first=first, second=len(decisions)-first)


def by(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[" | ".join(str(row[field]) for field in fields)].append(row)
    return {k: tally(v) for k, v in sorted(groups.items())}


def intervals(rows, pair=None):
    """Resample whole photographs, preserving their correlated votes."""
    per_photo = defaultdict(list)
    for r in rows:
        values = [int(detected(r))]
        if pair:
            values.append(int(r["result"] == pair[0]) - int(r["result"] == pair[1]))
        per_photo[r["source"]].append(values)
    data = np.array([np.mean(per_photo[k], axis=0) for k in sorted(per_photo)])
    draws = np.random.default_rng(20261231).integers(len(data), size=(10000, len(data)))
    lo, hi = np.percentile(data[draws].mean(axis=1), [2.5, 97.5], axis=0)
    names = ["detected_fraction", "net_preference"] if pair else ["detected_fraction"]
    return {k: dict(estimate=float(m), ci95=[float(l), float(h)])
            for k, m, l, h in zip(names, data.mean(axis=0), lo, hi, strict=True)}


def cohort(rows, primary, design):
    table = {}
    raw = {}
    for pair in design.PAIRS:
        name = "/".join(pair)
        group = [r for r in rows if r["comparison"] == name]
        item = tally(group)
        if item["pairs"] != 12 or item["photos"] != 12:
            raise ValueError("Incomplete photo-level comparison")
        item.update(intervals(group, pair))
        if primary:
            a, b = (item["votes"][k] for k in pair)
            raw[name] = sign_test(a, b)
            item["decisive"] = a + b
        table[name] = item
    for name, adjusted in holm(raw).items():
        table[name].update(p=raw[name], p_holm=adjusted)
    return dict(overall=tally(rows) | intervals(rows), matchups=table,
                by_group=by(rows, "group"), by_look=by(rows, "look"),
                by_direction=by(rows, "direction"), by_edit=by(rows, "instruction"),
                by_hue=by([r for r in rows if r["hue"]], "hue"),
                **{"matchup_by_" + k: by(rows, "comparison", k) for k in ("group", "direction", "look", "first")})


def controls(rows, originals):
    redundant = [r for r in rows if r["kind"] == "repeat"]
    same = [r for r in rows if r["kind"] == "identical"]
    # A repeated trial can occur before the primary in the randomized order.
    index = {(r["source"], r["comparison"]): r for r in originals}
    matches = [(index[r["source"], r["comparison"]], r) for r in redundant]
    decisive = [(a, b) for a, b in matches if {a["choice"], b["choice"]} <= {"A", "B"}]
    known = [(a, b) for a, b in matches if "Neither" not in (a["choice"], b["choice"])]
    def agree(pairs):
        return sum(a["result"] == b["result"] for a, b in pairs)
    return dict(identical=dict(pairs=len(same), choices=Counter(r["choice"] for r in same),
                               false_alarms=sum(map(detected, same)), **intervals(same)),
                repeats=dict(pairs=len(matches), same_outcome=agree(matches),
                             both_decisive=len(decisive), same_winner=agree(decisive),
                             known_visibility=len(known),
                             same_visibility=sum(detected(a) == detected(b) for a, b in known),
                             links=[[a["pair"], b["pair"]] for a, b in matches]))


def analyze(key, scores):
    design = selection.STUDIES[key["label"]]
    rows = blind.resolve(key, scores, design.LABEL)
    real = [r for r in rows if r["kind"] == "primary"]
    report = dict(label=design.LABEL, study_id=key["study_id"], overall=tally(real), checks=controls(rows, real),
                  by_matchup=by(real, "comparison"), by_block=by(real, "block"),
                  by_group=by(real, "group"), by_direction=by(real, "direction"),
                  by_look=by(real, "look"), by_first=by(real, "first"),
                  by_hue=by([r for r in real if r["hue"]], "hue", "group"))
    for name in design.COHORTS:
        report[name] = cohort([r for r in real if r["cohort"] == name], name == "typical", design)
    return report, rows


def summary(report):
    design = selection.STUDIES[report["label"]]
    lines = ["# " + design.LABEL, "", "Each count below excludes the reliability checks.",
             "Detected counts A, B and Tie. Neither leaves visibility unknown.",
             "The margin is the first option's wins minus the second option's wins per photograph.",
             "Intervals resample photographs 10,000 times. Only the typical comparisons enter the sign tests.",
             "", "| Sample | Comparison | Wins | Same | Tie | Neither | Detected | Margin [95% CI] | Holm p |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in design.COHORTS:
        for pair, item in report[name]["matchups"].items():
            a, b = pair.split("/")
            v = item["votes"]
            m = item["net_preference"]
            l, h = m["ci95"]
            p = f"{item['p_holm']:.4f}" if "p_holm" in item else "—"
            lines.append(f"| {name} | {a} vs {b} | {v[a]}–{v[b]} | {v['Same']} | {v['Tie']} | {v['Neither']} "
                         f"| {item['detected']}/{item['pairs']} | {m['estimate']:+.2f} [{l:+.2f}, {h:+.2f}] | {p} |")
    s, r = (report["checks"][k] for k in ("identical", "repeats"))
    d = report["overall"]
    lines += ["", f"Identical checks produced {s['false_alarms']} reports of a difference in {s['pairs']} trials.",
              f"Swapped presentations agreed on {r['same_outcome']} of {r['pairs']} outcomes.",
              f"Both votes were decisive {r['both_decisive']} times and agreed on the model {r['same_winner']} times.",
              f"A won {d['sides'].get('A', 0)} times and B won {d['sides'].get('B', 0)} times. "
              f"The first view won {d['first']} times and the second won {d['second']} times.",
              "", "These results concern one reviewer. A weak signal cannot establish equivalence.",
              "Inspect consistency and side bias before considering any change to flat compensation."
              if design is pg_hk_edits else
              "Values are Toning Shadows EV relative to 203 nits. Check consistency and side bias before choosing."]
    return "\n".join(lines) + "\n"


def illustrations(key, evidence, site, output):
    """Private examples at the largest large-edit J difference within each cell."""
    design = pg_hk_edits
    blind.check_key(key, design.LABEL)
    index = defaultdict(dict)
    for row in key["pairs"]:
        if row["kind"] != "primary":
            continue
        lookup = index[row["source"]]
        for role in blind.VIEWS:
            label = "original" if role == "O" else row[role[0]] + role[1]
            lookup[label] = (site / "pairs" / f"{row['pair']}-{role}.jpg", row["hashes"][role])
    if index.keys() != evidence.keys():
        raise ValueError("Mismatched private measurements")
    lines = ["# H–K response examples", "",
             "Each row shows Original, flat, ACES-inspired and modCAM16-inspired in that order.",
             "The top row uses Small and the bottom row uses Large. The thumbnails are for orientation.",
             "Each example maximizes the 99.5th percentile of absolute ΔJ for a Large edit in its group.",
             "The measurements use signed J before the display transform. The thumbnails show displayed color."]
    for group in design.GROUPS:
        for sample in design.COHORTS:
            delta, source, pair = max(
                (data["levels"]["2"]["delta_j"][pair]["p995_abs"], source, pair)
                for source, data in evidence.items() for pair in MATCHUPS
                if (data["edit"]["group"], data["edit"]["cohort"]) == (group, sample))
            edit = evidence[source]["edit"]
            sheet = Image.new("RGB", (4*480, 2*300), (25, 25, 25))
            for j in (1, 2):
                for i, label in enumerate(["original"] + [law + str(j) for law in hk.LAWS]):
                    path, digest = index[source][label]
                    if blind.digest(path) != digest:
                        raise ValueError("Private example and key disagree")
                    with Image.open(path) as photo:
                        profile = photo.info["icc_profile"]
                        photo.thumbnail((478, 298), Image.Resampling.LANCZOS)
                        sheet.paste(photo, (i*480 + (480-photo.width)//2, (j-1)*300 + (300-photo.height)//2))
            image = f"{group}-{sample}.jpg"
            sheet.save(output / image, quality=96, subsampling=0, icc_profile=profile)
            lines += ["", f"## {group} · {sample}", "", f"{source} · {edit['look']} · {edit['instruction']}",
                      "", f"Largest separation at Large was {delta:.3f} J for {pair}.", "",
                      "| Weight | Small mean ΔJ | Large mean ΔJ | Large mean absolute ΔJ |",
                      "|---|---:|---:|---:|"]
            for law in hk.LAWS:
                a, b = (evidence[source]["levels"][n]["delta_j"][law] for n in ("1", "2"))
                lines.append(f"| {law} | {a['mean']:+.3f} | {b['mean']:+.3f} | {b['mean_abs']:.3f} |")
            lines += ["", f"![{group} {sample}]({image})"]
    (output / "examples.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "key", "measurements", "review", "scores"):
        parser.add_argument("--" + name, type=Path, required=name in ("output-dir", "key"))
    args = parser.parse_args()
    key = blind.read(args.key)
    output = args.output_dir
    output.mkdir(exist_ok=True, parents=True)
    if args.scores:
        report, rows = analyze(key, blind.read(args.scores))
        for name, data in (("analysis", report), ("judgments", rows)):
            (output / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        (output / "summary.md").write_text(summary(report))
    else:
        illustrations(key, blind.read(args.measurements), args.review, output)


if __name__ == "__main__":
    main()
