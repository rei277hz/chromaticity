"""Decode the complete PG-Hue-001 review only against its matching private key."""
import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from pathlib import Path

FIELDS = ("smoothness", "preference")
SIDES = ("A", "B")
CHOICES = (*SIDES, "Same", "Tie", "Neither")


def read_export(text):
    """Read a complete viewer export. Each CSV row carries the study ID."""
    if text.lstrip().startswith("{"):
        return json.loads(text)
    reader = csv.DictReader(StringIO(text, newline=""), strict=True)
    if reader.fieldnames != ["pair", *FIELDS, "notes", "study_id"]:
        raise ValueError("Unexpected score columns")
    rows = list(reader)
    identifiers = {r.pop("study_id") for r in rows}
    if len(identifiers) != 1 or any(None in r for r in rows):
        raise ValueError("Inconsistent study IDs or extra columns")
    return dict(study_id=identifiers.pop(), scores=rows)


def decode(key, scores):
    if scores.get("study_id") != key["study_id"]:
        raise ValueError("Study ID mismatch")
    pairs, responses = key["pairs"], scores.get("scores")
    if not isinstance(responses, list) or len(responses) != len(pairs) or len(pairs) != 48:
        raise ValueError("Expected all 48 responses")
    result = []
    for pair, row in zip(pairs, responses, strict=True):
        if (not isinstance(row, dict) or row.get("pair") != pair["pair"]
                or not isinstance(row.get("notes"), str) or any(row.get(f) not in CHOICES for f in FIELDS)):
            raise ValueError(f"Invalid or out of order response for {pair['pair']}")
        chosen = {f: pair.get(row[f], row[f]) for f in FIELDS}
        result.append(dict(pair, votes={f: row[f] for f in FIELDS}, chosen=chosen, notes=row["notes"]))
    return result


def analyze(key, scores):
    rows = decode(key, scores)
    primary = {(r["range"], r["source"]): r for r in rows if r["kind"] == "primary"}
    repeats = []
    for r in rows:
        if r["kind"] != "repeat":
            continue
        orig = primary[r["range"], r["source"]]
        repeats.append(dict(pair=r["pair"], original=orig["pair"],
                            agreement={f: orig["chosen"][f] == r["chosen"][f] for f in FIELDS}))
    identical = [r for r in rows if r["kind"] == "identical"]
    questions = {}
    for f in FIELDS:
        factors, by_view, ordering = defaultdict(Counter), defaultdict(Counter), Counter()
        for r in primary.values():
            choice, winner = r["votes"][f], r["chosen"][f]
            factor = r["factor"]
            change_view = factor.startswith("view_")
            if choice in SIDES:
                ordering["first" if choice == r["first"] else "second"] += 1
                winner = winner.split("/")[2 if change_view else 1]
            group = r["range"] + " / " + factor
            factors[group][winner] += 1
            if not change_view:
                by_view[r["A"].split("/")[2]][winner] += 1
        questions[f] = dict(primary=Counter(r["votes"][f] for r in primary.values()),
                            by_factor=factors, settings_won_by_view=by_view, order=ordering,
                            identical=Counter(r["votes"][f] for r in identical),
                            repeat_matches=sum(r["agreement"][f] for r in repeats))
    conflicts = [r["pair"] for r in primary.values() if set(r["votes"].values()) == set(SIDES)]
    return dict(study_id=key["study_id"], primary=len(primary), repeats=repeats, identical=len(identical),
                questions=questions, opposing_winners=conflicts, rows=rows)


def counts(totals):
    return ", ".join(f"{k} {v}" for k, v in sorted(totals.items())) or "None"


def markdown(data):
    lines = ["# PG-Hue-001 · Blind votes", "",
             f"One observer, {data['primary']} primary pairs, {len(data['repeats'])} reversed repeats and "
             f"{data['identical']} identical checks. Only primary pairs contribute to the comparisons. "
             "Same means indistinguishable, Tie means different but equally good, and Neither rejects both.",
             "", "Pairs with opposite smoothness and preference winners · " +
             (", ".join(data["opposing_winners"]) or "None"), ""]
    for field, d in data["questions"].items():
        lines += [f"## {field.title()}", "",
                  "Primary votes · " + counts(d["primary"]),
                  "", "First image shown versus second among side choices · " + counts(d["order"]),
                  "", "Identical pairs · " + counts(d["identical"]),
                  "", f"Agreement after decoding the reversed sides · {d['repeat_matches']}/{len(data['repeats'])}",
                  "", "| Range / comparison | Outcomes |", "|---|---|"]
        lines.extend(f"| {factor} | {counts(totals)} |" for factor, totals in sorted(d["by_factor"].items()))
        lines.append("")
    lines += ["## Trials", "", "Renditions are listed in gamut / setting / view order. "
              "The individual rows keep the two questions and the matched view comparisons separate.", "",
              "| Pair | Type | Factor | A | B | Smoother | Preferred | Notes |", "|---|---|---|---|---|---|---|---|"]
    for row in data["rows"]:
        notes = row["notes"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        notes = " ".join(notes.splitlines()).replace("|", "&#124;")
        lines.append(f"| {row['pair']} | {row['kind']} | {row['factor']} | {row['A']} | {row['B']} | "
                     f"{row['chosen']['smoothness']} | {row['chosen']['preference']} | {notes} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = analyze(json.loads(args.key.read_text()), read_export(args.scores.read_text(encoding="utf-8-sig")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "results.md").write_text(markdown(data))
