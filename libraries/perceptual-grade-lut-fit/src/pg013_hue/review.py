"""Deterministic masked pairs. The key is a separate, private Buck artifact."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from ..pg_blind import fingerprint, viewer
from . import charts as c


def _schedule(hdr):
    rng = Random(f"{c.LABEL}/{'HDR' if hdr else 'SDR'}")
    rows = []
    # Counterbalance sides within each single-control comparison, and reverse
    # each view matchup between off and full. The HDR section is separate.
    items = list(c.comparisons(hdr))
    view_sides = {}
    offsets = [0, 0, 1, 1]
    rng.shuffle(offsets)
    for i, (factor, a, b) in enumerate(items):
        if factor in c.CONTRASTS:
            flip = (i // 4 + offsets[i % 4]) % 2
        else:
            match = a[2], b[2]
            if match not in view_sides:
                view_sides[match] = rng.randrange(2)
            flip = view_sides[match] ^ int(factor == "view_full")
        left, right = (b, a) if flip else (a, b)
        rows.append(dict(kind="primary", factor=factor, A=left, B=right, source=i))
    for i in ([2] if hdr else [1, 24]):
        r = rows[i]
        rows.append(dict(r, A=r["B"], B=r["A"], kind="repeat"))
    for i in ([4] if hdr else [11, 18]):
        r = rows[i]
        rows.append(dict(r, B=r["A"], kind="identical"))
    for _ in range(20000):
        rng.shuffle(rows)
        # Do not put the same image on adjacent trials. Separate the checks
        # from their source before picking independent initial views.
        if any({a["A"], a["B"]} & {b["A"], b["B"]} for a, b in zip(rows, rows[1:])):
            continue
        if all(a["source"] != b["source"] or j - i >= (6 if hdr else 12)
               for i, a in enumerate(rows) for j, b in enumerate(rows) if i < j):
            break
    else:
        raise ValueError("Cannot separate checks")
    for offset in range(0, len(rows), 12):
        first = list("AB" * 6)
        rng.shuffle(first)
        for row, side in zip(rows[offset:offset+12], first, strict=True):
            yield dict(row, first=side, range="HDR" if hdr else "SDR")


def inventory(folders):
    sources, paths = {}, {}
    for folder in folders:
        data = json.loads((folder / "metadata.json").read_text())
        if data["chart"] != c.contract():
            raise ValueError("Wrong chart specifications")
        for view, digest in data["images"].items():
            name = (data["gamut"], data["setting"], view)
            if name in paths:
                raise ValueError("Duplicate rendition")
            path = folder / (view + ".png")
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Render digest mismatch")
            paths[name] = path
            sources["/".join(name)] = dict(png=digest, signal=data["signal"])
        current = dict(chart=data["chart"], atlas=data["atlas"], pipeline=data["pipeline"])
        if folder != folders[0] and current != common:
            raise ValueError("Inconsistent render pipelines")
        common = current
    if sorted(paths) != c.renditions():
        raise ValueError("Missing or unexpected images")
    order = [*_schedule(False), *_schedule(True)]
    pairs = [dict(r, pair=f"{i:03d}", A="/".join(r["A"]), B="/".join(r["B"]))
             for i, r in enumerate(order, 1)]
    # Build paths affect the host binary hash. The study ID depends on the
    # actual images and assignments, not the paths of identical renderers.
    key = dict(**common, pairs=pairs, sources=sources)
    key["study_id"] = fingerprint([common["chart"], common["atlas"], pairs, sources])
    return key, {"/".join(k): v for k, v in paths.items()}


def package(output, key, paths, template):
    public = output / "site"
    (public / "pairs").mkdir(parents=True, exist_ok=True)
    for row in key["pairs"]:
        for side in "AB":
            copyfile(paths[row[side]], public / "pairs" / f"{row['pair']}-{side}.png")
    votes = dict(a="A", b="B", s="Same", t="Tie", n="Neither")
    html = viewer(template, key, label=c.LABEL, title="Gradient review", folder="pairs",
                  hint="Top · saturation rises ↑ &nbsp; Middle · lightness rises ↑ &nbsp; Bottom · red, green and blue–cyan details",
                  question="Smoother gradient", choices=dict(smoothness=votes, preference=votes))
    (public / "index.html").write_text(html)
    (output / "key.json").write_text(json.dumps(key, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("renders", type=Path, nargs="+")
    args = parser.parse_args()
    package(args.output_dir, *inventory(args.renders), args.template)
