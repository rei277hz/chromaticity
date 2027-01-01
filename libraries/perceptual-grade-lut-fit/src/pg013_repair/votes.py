"""Decode PG-Repair-001 exports after review. Count each primary matchup once."""
import argparse
from collections import Counter, defaultdict
import csv
from html import escape
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .. import b27_hdr as pq
from . import review, study


def read_export(text):
    if text.lstrip().startswith("{"):
        return json.loads(text)
    reader = csv.DictReader(StringIO(text, newline=""), strict=True)
    if reader.fieldnames != ["pair", *review.CHOICES, "notes", "study_id"]:
        raise ValueError("Unexpected score columns")
    rows = list(reader)
    identifiers = {row.pop("study_id") for row in rows}
    if len(identifiers) != 1 or any(None in r for r in rows):
        raise ValueError("Inconsistent CSV study ID or extra columns")
    return dict(study_id=identifiers.pop(), scores=rows)


def decode(key, export):
    if key["label"] != study.LABEL or export.get("study_id") != key["study_id"]:
        raise ValueError("Wrong study ID")
    votes = export.get("scores")
    if not isinstance(votes, list) or len(votes) != len(key["pairs"]):
        raise ValueError("Expected one complete response per pair")
    for r, vote in zip(key["pairs"], votes, strict=True):
        if (not isinstance(vote, dict) or vote.get("pair") != r["pair"]
                or not isinstance(vote.get("notes"), str)
                or any(vote.get(q) not in choices.values() for q, choices in review.CHOICES.items())):
            raise ValueError(f"Incomplete, invalid or out-of-order response at {r['pair']}")
        use, pref = vote["usability"], vote["preference"]
        yield dict(r, votes=vote, usability=r.get(use, use), preference=r.get(pref, pref),
                   acceptable=[r[s] for s in "AB" if use in ("Both", s)],
                   diagnostic=key["trials"][r["id"]]["transitions"]["flagged"] > 0)


def summarize(rows):
    shown = Counter(r[s] for r in rows for s in "AB")
    usable = Counter(role for r in rows for role in r["acceptable"])
    return dict(pairs=len(rows), scenes=len({r["source"] for r in rows}),
                choices=Counter(r["preference"] for r in rows),
                usability=Counter(r["usability"] for r in rows),
                neither=sum(r["usability"] == "Neither" for r in rows),
                roles={role: dict(usable=usable[role], shown=n, rate=usable[role]/n)
                       for role, n in sorted(shown.items())})


def analyze(key, export):
    trials = list(decode(key, export))
    primary = {r["id"]: r for r in trials if r["kind"] == "primary"}
    rows = list(primary.values())
    repeats, identical = [], []
    for row in trials:
        if row["kind"] == "repeat":
            original = primary[row["id"]]
            repeats.append(dict(pair=row["pair"], original=original["pair"],
                                usability=row["usability"] == original["usability"],
                                preference=row["preference"] == original["preference"]))
        elif row["kind"] == "identical":
            identical.append(dict(row["votes"], symmetric=row["usability"] in ("Both", "Neither"),
                                  indistinguishable=row["preference"] == "Same"))
    groups = {}
    for field in ("match", "arm", "density", "gamut", "view", "range", "content", "diagnostic"):
        bins = defaultdict(list)
        for r in rows:
            value = " / ".join(study.MATCHES[r[field]][:2]) if field == "match" else str(r[field])
            bins[value].append(r)
        groups[field] = {k: summarize(v) for k, v in sorted(bins.items())}
    # Compare only cells for which both settings were voted on the same input.
    matched = []
    for r in rows:
        if r["arm"] != "matched":
            continue
        for p in rows:
            if (p["match"] + 2 == r["match"]
                    and all(r[k] == p[k] for k in ("source", "density", "view", "gamut"))):
                matched.append(dict(preset=p["pair"], matched=r["pair"], before=p["preference"],
                                    after=r["preference"], usability=[p["usability"], r["usability"]]))
    side = [r for r in rows if r["votes"]["preference"] in ("A", "B")]
    return dict(study_id=key["study_id"], primary=summarize(rows), groups=groups, matched=matched,
                neither_preferences=Counter(r["preference"] for r in rows if r["usability"] == "Neither"),
                side=Counter(r["votes"]["preference"] for r in side),
                first=sum(r["votes"]["preference"] == r["first"] for r in side),
                repeats=repeats, identical=identical, rows=trials,
                coverage=key["coverage"], diagnostics=key["trials"])


def counts(c):
    return ", ".join(f"{v} {k}" for k, v in sorted(c.items())) or "None"


def hdr_differences(site, row):
    """Describe the same visible regions on both sides, independently of the vote."""
    images = [pq.decode((site / "repair" / f"{row['pair']}-{s}.png").read_bytes()) for s in "AB"]
    a, b = map(pq.reduced, images)
    changed = np.linalg.norm((a-b) * (720., 360., 720.), axis=-1) >= pq.DISTANCE
    if changed.mean() != row["frame"] or not changed.any():
        raise ValueError(f"Unexpected HDR visibility for pair {row['pair']}")
    # Average only the native pixels in each selected block, including edge blocks.
    n = pq.SCREEN["block"]
    y, x = np.where(changed)
    y = n*y[:, None, None] + np.arange(n)[:, None]
    x = n*x[:, None, None] + np.arange(n)
    h, w = images[0].shape[:2]
    valid = (y < h) & (x < w)

    def luminance(image):
        light = pq._NITS[image[np.minimum(y, h-1), np.minimum(x, w-1)]]
        # BT.2020 linear RGB to display Y in cd/m².
        values = light @ (0.2627, 0.6780, 0.0593)
        return (values * valid).sum(axis=(1, 2)) / valid.sum(axis=(1, 2))

    def chroma(lab):
        return np.hypot(360. * lab[..., 1][changed], 720. * lab[..., 2][changed])

    ya, yb = map(luminance, images)
    ca, cb = map(chroma, (a, b))
    return dict(blocks=int(changed.sum()), median_nits=[float(np.median(v)) for v in (ya, yb)],
                median_chroma=[float(np.median(v)) for v in (ca, cb)],
                a_dimmer=float(np.mean(ya < yb)), a_less_chromatic=float(np.mean(ca < cb)))


def markdown(summary):
    p = summary["primary"]
    lines = ["# PG-Repair-001 · Blind review", "",
             f"One observer judged {p['pairs']} visible primary pairs across {p['scenes']} sources. "
             f"Neither side was usable in {p['neither']} pairs. Preferences in these pairs were "
             + counts(summary["neither_preferences"]) + ".", "",
             "Same means indistinguishable. Tie means visible difference without a preference. "
             "Rates use appearances of a setting as the denominator. Shared pairs count once. "
             "Selection favors visible differences, so these results describe the selected scenes.", "",
             "High is High Knee, p2 is Compression 2, p12 is Compression 1.2 and p12_matched adjusts Protection "
             "to match the cone edge. All settings use Full. The diagnostic flag marks a large step "
             "in a display probe with a much smaller step in the peer renderer. It cannot establish causation.", "",
             "| Group | Pairs | Usable / shown | Neither | Preferences |",
             "|---|---:|---|---:|---|"]
    for field, groups in {"overall": {"all": p}, **summary["groups"]}.items():
        for k, group in groups.items():
            rates = ", ".join(f"{name} {r['usable']}/{r['shown']} ({r['rate']:.0%})"
                              for name, r in group["roles"].items())
            lines.append(f"| {field} · {k} | {group['pairs']} | {rates} | {group['neither']} | "
                         f"{counts(group['choices'])} |")
    lines += ["", "## Controls", "",
              f"Side preferences · {counts(summary['side'])}. First shown won {summary['first']} times.", ""]
    for r in summary["repeats"]:
        lines.append(f"- Reversed pair {r['pair']} versus {r['original']} · "
                     f"Usability agreement {r['usability']}, preference agreement {r['preference']}")
    for r in summary["identical"]:
        lines.append(f"- Identical pair {r['pair']} · {r['usability']}, {r['preference']}")
    lines += ["", "## Preset and edge-matched on the same scene", ""]
    for r in summary["matched"]:
        lines.append(f"- {r['preset']} → {r['matched']} · {r['before']} → {r['after']} preferred, "
                     f"{r['usability'][0]} → {r['usability'][1]} usable")
    if summary.get("hdr"):
        lines += ["", "## Visible HDR regions", "",
                  "Only native blocks with ΔEITP ≥ 5 enter these measurements. Each side uses the same "
                  "blocks. Y is the block mean of decoded BT.2020 luminance. Chroma is distance to the "
                  "neutral axis in the chromatic plane of ΔEITP. These describe the encoded signal. "
                  "Actual display output and perceived brightness can differ.", "",
                  "| Pair | Blocks | Median Y in nits A / B | A dimmer | Median chroma A / B | A less chromatic |",
                  "|---|---:|---:|---:|---:|---:|"]
        for pair, data in summary["hdr"].items():
            ya, yb = data["median_nits"]
            ca, cb = data["median_chroma"]
            lines.append(f"| {pair} | {data['blocks']} | {ya:.2f} / {yb:.2f} | {data['a_dimmer']:.1%} | "
                         f"{ca:.2f} / {cb:.2f} | {data['a_less_chromatic']:.1%} |")
    lines += ["", "## Individual trials", "",
              "| Pair | Type | Source | View | Gamut | Density | A | B | Usable | Preferred | Flag | Notes |",
              "|---|---|---|---|---|---:|---|---|---|---|---|---|"]
    for row in summary["rows"]:
        note = " ".join(escape(row["votes"]["notes"]).splitlines()).replace("|", "&#124;")
        values = [str(row[k]) for k in ("pair", "kind", "source", "view", "gamut", "density", "A", "B",
                                        "usability", "preference", "diagnostic")]
        lines.append("| " + " | ".join([*values, note]) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(json.loads(args.key.read_text()), read_export(args.scores.read_text(encoding="utf-8-sig")))
    summary["hdr"] = {r["pair"]: hdr_differences(args.site, r) for r in summary["rows"]
                      if r["kind"] == "primary" and r["range"] == "HDR"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    (args.output_dir / "results.md").write_text(markdown(summary))
