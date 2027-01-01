"""Keep numbered assets and presentation order public, all conditions and diagnostics private."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from ..pg_blind import fingerprint, viewer
from . import study


CHOICES = dict(usability=dict(a="A", b="B", y="Both", n="Neither"),
               preference=dict(a="A", b="B", s="Same", t="Tie"))


def schedule(selected, dr):
    """Side balance within each matchup, independent initial views, separated controls."""
    rng = Random(study.LABEL + "/order/" + dr)
    rows = []
    for i, (a, b, _) in enumerate(study.MATCHES):
        group = [r for r in selected if r["range"] == dr and r["match"] == i]
        rng.shuffle(group)
        flip = rng.randrange(2)
        for r in group:
            left, right = (b, a) if flip else (a, b)
            rows.append(dict(r, kind="primary", A=left, B=right))
            flip ^= 1
    if not rows:
        return []
    # Pick disjoint controls from different scenes, preferring less frequent images.
    usage = Counter(r["source"] for r in rows)
    rng.shuffle(rows)
    checks = {}
    for r in sorted(rows, key=lambda item: usage[item["source"]]):
        checks.setdefault(r["source"], r)
    for i, r in enumerate(list(checks.values())[:min(4, len(rows)//3)]):
        if i % 2 == 0:
            rows.append(dict(r, kind="repeat", A=r["B"], B=r["A"]))
        else:
            side = rng.choice("AB")
            rows.append(dict(r, kind="identical", A=r[side], B=r[side]))
    # Separate identical and repeated images, then maximize scene spacing.
    best, best_cost = rows.copy(), None
    for _ in range(4000):
        rng.shuffle(rows)
        previous, originals = {}, {}
        cost = 0
        for i, r in enumerate(rows):
            src, primary = r["source"], r["id"]
            cost += max(0, 5 - i + previous.get(src, -5))**2
            cost += 1000 * max(0, len(rows)//2 - i + originals.get(primary, -len(rows)))
            previous[src] = originals[primary] = i
        if best_cost is None or cost < best_cost:
            best, best_cost = rows.copy(), cost
    # The first judgment on each source condition must be the primary.
    # Swap within a condition to preserve the optimized spacing.
    primary = {r["id"]: i for i, r in enumerate(best) if r["kind"] == "primary"}
    for i, row in enumerate(best):
        j = primary[row["id"]]
        if row["kind"] != "primary" and i < j:
            best[i], best[j] = best[j], best[i]
    # Alternate inside each A/B orientation so a particular model cannot
    # systematically appear first even when side counts are exactly balanced.
    offset = rng.randrange(2)
    for i, (a, b, _) in enumerate(study.MATCHES):
        for left in (a, b):
            group = [r for r in best if r["kind"] == "primary" and r["match"] == i and r["A"] == left]
            rng.shuffle(group)
            for r in group:
                r["first"] = "AB"[offset]
                offset ^= 1
    controls = [r for r in best if r["kind"] != "primary"]
    rng.shuffle(controls)
    for r in controls:
        r["first"] = "AB"[offset]
        offset ^= 1
    return best


def inventory(selection, renders):
    trials, paths = {}, {}
    for path in sorted(renders.glob("*/summary.json")):
        for data in json.loads(path.read_text()):
            i = data["id"]
            row = selection["selected"][i]
            a, b, _ = study.MATCHES[row["match"]]
            if (i in trials or row["id"] != i or set(data["images"]) != {a, b}
                    or not study.eligible(data["frame"], data["local"])
                    or data["images"][a]["png"] == data["images"][b]["png"]):
                raise ValueError("Unexpected, indistinguishable or duplicate replay")
            for role, info in data["images"].items():
                file = path.parent / info["file"]
                if sha256(file.read_bytes()).hexdigest() != info["png"]:
                    raise ValueError("Corrupt image")
                paths[i, role] = file
            trials[i] = data
    if len(trials) != len(selection["selected"]):
        raise ValueError("Missing native replay")
    order = [r for dr in ("SDR", "HDR") for r in schedule(selection["selected"], dr)]
    pairs = [dict(r, pair=f"{i:03d}") for i, r in enumerate(order, 1)]
    key = dict(label=study.LABEL, pairs=pairs, trials=[trials[i] for i in range(len(trials))],
               atlas=selection["atlas"], pipeline=selection["pipeline"], coverage=selection["coverage"])
    # Include the actual quantized images and scene signals. Avoid hashing the
    # compiled host, whose build paths can vary between identical builds.
    signals = [[(role, info["png"], info["ap1"]) for role, info in sorted(t["images"].items())]
               for t in key["trials"]]
    key["study_id"] = fingerprint([key["label"], CHOICES, key["atlas"], pairs, signals])
    return key, paths


def package(directory, key, paths, guide, notices):
    public = directory / "site"
    (public / "repair").mkdir(parents=True, exist_ok=True)
    for r in key["pairs"]:
        for side in "AB":
            copyfile(paths[r["id"], r[side]], public / "repair" / f"{r['pair']}-{side}.png")
    html = viewer(guide, key, label=study.LABEL, folder="repair", title="Scene review",
                  hint="Check saturated colors and highlight detail. Use 100% to inspect edges and transitions.",
                  question="Which could you use?", choices=CHOICES)
    (public / "index.html").write_text(html)
    credits = ("Private visual review. Please do not redistribute the images.\n"
               "Scene-Referred Image Collection · https://github.com/gralk/images/tree/"
               "f5a685002f0cb4e6f287ef7d9b6b11613580f5e2\n"
               "Includes material credited to ARRI, HDM VMLab and the ACES working groups.\n\n")
    (public / "NOTICES.txt").write_text(credits + notices.read_text().replace(
        "ACES Output Transform sample frames 0062, 0063 and 0070", "ACES Output Transform sample frames"))
    (directory / "key.json").write_text(json.dumps(key, indent=2, sort_keys=True, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "guide", "notices", "selection", "renders"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    package(args.output_dir, *inventory(json.loads(args.selection.read_text()), args.renders),
            args.guide, args.notices)
