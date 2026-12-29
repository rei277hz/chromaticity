"""Extend the original blind B27 SDR round with visible, full-frame HDR pairs."""
import argparse
from collections import Counter, defaultdict
from itertools import cycle, islice
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from . import b20_pack, b21_pack, b27_pack


LABEL = "B27-round-002"
VIEWS = ("ACES_HDR", "OpenDRT_HDR")
SDR_PAIRS = 45
HDR_LIMIT = 96 - SDR_PAIRS


def candidates(pool, original):
    """Check the original identity, matched settings and all 800 HDR comparisons."""
    manifest, pairs = original["manifest"], original["pairs"]
    if (manifest["label"] != b27_pack.LABEL or len(pairs) != SDR_PAIRS or
            b21_pack.fingerprint([manifest, pairs]) != original["study_id"]):
        raise ValueError("Expected the original 45-pair SDR review")
    pipeline = pool["pipeline"]
    if (pipeline["views"].keys() != set(VIEWS) or
            any(pipeline[k] != manifest["pipeline"][k] for k in ("grade_sha256", "lut_sha256"))):
        raise ValueError("Expected both HDR views and the same B27 grade and cone samples")
    settings, screen = pool["settings"], pool["screen"]
    roles = {(v["density"], v["law"]): k for k, v in settings.items()}
    if (len(settings) != 8 or roles.keys() != {(d, law) for d in b27_pack.DENSITIES for law in b27_pack.LAWS}
            or any(p[side] not in settings.values() for p in pairs for side in "AB")):
        raise ValueError("Expected identical SDR and HDR controls")
    for source, info in sorted(pool["sources"].items()):
        hashes = info["png_sha256"]
        if hashes.keys() != {f"{v}-{role}" for v in VIEWS for role in settings}:
            raise ValueError(f"Incomplete HDR renditions for {source}")
        for view in VIEWS:
            for d in b27_pack.DENSITIES:
                row = info["evidence"][view][str(d)]
                frame, local = row["frame"], row["local"]
                evident = frame >= screen["minimum"] or local >= screen["local_minimum"]
                if not (0 <= frame <= 1 and 0 <= local <= 1) or row["evident"] != evident:
                    raise ValueError(f"Invalid HDR visibility measurement for {source}")
                if not evident:
                    continue
                keys = [roles[d, law] for law in b27_pack.LAWS]
                images = sorted(hashes[f"{view}-{role}"] for role in keys)
                if images[0] == images[1]:
                    raise ValueError("Identical PNGs cannot pass the HDR screen")
                yield dict(source=source, view=view, density=d, roles=keys, comparison=f"{view}/{d}",
                           stimulus=b21_pack.fingerprint(images))


def select(rows, sdr):
    """Use every eligible photograph before repeating any within the HDR section."""
    remaining = list(rows)
    Random(LABEL + "/coverage").shuffle(remaining)
    previous = Counter(p["source"] for p in sdr)
    scenes, groups, directions = Counter(), Counter(), Counter()
    chosen = []
    while remaining and len(chosen) < HDR_LIMIT:
        available = Counter(r["comparison"] for r in remaining)

        def priority(row):
            name, group = row["source"], row["comparison"]
            return (scenes[name], groups[group], directions[name, row["view"], row["density"] > 0],
                    previous[name], available[group])

        pick = min(remaining, key=priority)
        chosen.append(pick)
        scenes[pick["source"]] += 1
        groups[pick["comparison"]] += 1
        directions[pick["source"], pick["view"], pick["density"] > 0] += 1
        remaining = [r for r in remaining if r["stimulus"] != pick["stimulus"]]
    return chosen


def schedule(chosen, sdr):
    """Balance both label assignments and the first law without changing the SDR section."""
    if not chosen:
        return
    rng = Random(LABEL + "/order")
    counts = Counter(row["comparison"] for row in chosen)
    # The original 45 pairs have one extra combination of Relative side and
    # first side. Put it last in every quartet so 96 pairs have 24 of each.
    prior = Counter(("A" if p["A"]["law"] == "relative" else "B", p["first"]) for p in sdr)
    (side, first), = [k for k, n in prior.items() if n == 12]
    other = {"A": "B", "B": "A"}
    labels = [(side, other[first]), (other[side], first)]
    rng.shuffle(labels)
    stream = cycle([*labels, (other[side], other[first]), (side, first)])
    assignments = {}
    # Even-sized strata consume complementary pairs. Odd strata can have
    # at most one extra A or B in either position.
    for group in sorted(counts, key=lambda g: counts[g] % 2):
        assignments[group] = list(islice(stream, counts[group]))
        rng.shuffle(assignments[group])

    pending = defaultdict(list)
    for row in rng.sample(chosen, len(chosen)):
        pending[row["source"]].append(row)
    # Give frequent photographs early slots. Respect the recency of the
    # final SDR photographs, even at the first HDR slot.
    gap = len(chosen) // max(map(len, pending.values()))
    last = {p["source"]: i for i, p in enumerate(sdr)}
    for index in range(len(sdr), len(sdr) + len(chosen)):
        def priority(name):
            previous = last.get(name, -gap)
            return max(0, previous + gap - index), -len(pending[name]), previous

        name = min(pending, key=priority)
        row = pending[name].pop()
        if not pending[name]:
            del pending[name]
        last[name] = index
        yield row, *assignments[row["comparison"]].pop()


def review(pool, original):
    rows = list(candidates(pool, original))
    prior, sdr = original["manifest"], original["pairs"]
    chosen = select(rows, sdr)
    sources, pairs = dict(prior["sources"]), list(sdr)
    hashes, renders = {}, {}
    for i, (row, side, first) in enumerate(schedule(chosen, sdr), SDR_PAIRS + 1):
        name, view, d = row["source"], row["view"], row["density"]
        info = pool["sources"][name]
        metadata = {k: v for k, v in info.items() if k not in ("evidence", "png_sha256")}
        if sources.setdefault(name, metadata) != metadata:
            raise ValueError(f"Mismatched SDR and HDR source {name}")
        gamut, _, _, display = pool["pipeline"]["views"][view]
        pair = f"{i:03d}"
        item = dict(pair=pair, source=name, first=first, gamut=gamut, view_id=view, view=display, density=d,
                    comparison=row["comparison"], screen=info["evidence"][view][str(d)])
        for key, role in zip((side, "B" if side == "A" else "A"), row["roles"], strict=True):
            item[key] = pool["settings"][role]
            request = f"{view}-{role}"
            digest = info["png_sha256"][request]
            renders.setdefault(name, {})[request] = digest
            hashes[f"{pair}-{key}.png"] = digest
        pairs.append(item)
    hdr = pool["pipeline"]
    pipeline = dict(prior["pipeline"], views=prior["pipeline"]["views"] | hdr["views"],
                    hdr={k: v for k, v in hdr.items() if k != "views"})
    manifest = dict(prior, label=LABEL, round=2, pipeline=pipeline, sources=sources, png_sha256=hashes,
                    hdr_screen=pool["screen"], hdr_pool_id=pool["pool_id"], original_study_id=original["study_id"],
                    sdr_pairs=SDR_PAIRS)
    delivery = dict(manifest=manifest, pairs=pairs, renders=renders, study_id=b21_pack.fingerprint([manifest, pairs]))
    counts = Counter(r["comparison"] for r in rows)
    selected = Counter(r["comparison"] for r in chosen)
    coverage = {key: dict(evident=counts[key], selected=selected[key])
                for key in (f"{v}/{d}" for v in VIEWS for d in b27_pack.DENSITIES)}
    summary = dict(sources=len(pool["sources"]), screened=len(coverage) * len(pool["sources"]), evident=len(rows),
                   distinct_pairs=len({r["stimulus"] for r in rows}), eligible_scenes=len({r["source"] for r in rows}),
                   sdr_pairs=SDR_PAIRS, hdr_pairs=len(chosen), hdr_scenes=len(renders), review_pairs=len(pairs),
                   review_scenes=len(sources), by_view_density=coverage)
    return delivery, summary


def package(delivery, static, replays, sdr, output):
    manifest = delivery["manifest"]
    images = {p.stem: p for directory in replays for p in directory.glob("*.png")}
    if images.keys() != set(manifest["png_sha256"].values()):
        raise ValueError("HDR replays do not match the selected PNGs")
    pairs = output / "pairs"
    pairs.mkdir()
    for filename, digest in (manifest["jpeg_sha256"] | manifest["png_sha256"]).items():
        source = sdr / "pairs" / filename if filename.endswith(".jpg") else images[digest]
        if b20_pack.digest(source) != digest:
            raise ValueError(f"Image checksum mismatch at {filename}")
        copyfile(source, pairs / filename)
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        b20_pack.write_review(stage, static, manifest, delivery["pairs"], label=LABEL)
        if b27_pack.read(stage / "reveal/key.json")["study_id"] != delivery["study_id"]:
            raise ValueError("Mismatched combined review identity")
        for name in ("index.html", "README.md", "scores.csv"):
            (stage / name).rename(output / name)


def report(judgments):
    return dict(b27_pack.report(judgments), SDR=b27_pack.report(judgments[:SDR_PAIRS]),
                HDR=b27_pack.report(judgments[SDR_PAIRS:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "package", "report"))
    for key in ("corpus", "grade", "lut", "opendrt", "original", "output-dir", "static", "selection", "sdr", "scores"):
        parser.add_argument("--" + key, type=Path)
    for key in ("recipe", "replay"):
        parser.add_argument("--" + key, type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "screen":
        pool = b27_pack.inventory(args)
        delivery, summary = review(pool, b27_pack.read(args.original))
        files = dict(inventory=pool, selection=delivery, summary=summary)
        (output / "reveal").mkdir()
        study = delivery["study_id"]
        files["reveal/key"] = dict(study_id=study, pairs=delivery["pairs"])
        files["reveal/manifest"] = dict(study_id=study, **delivery["manifest"])
    elif args.mode == "package":
        package(b27_pack.read(args.selection), args.static, args.replay, args.sdr, output)
        return
    else:
        judgments = b27_pack.resolve(b27_pack.read(args.selection), b27_pack.read(args.scores))
        files = dict(judgments=judgments, analysis=report(judgments))
    for name, data in files.items():
        b20_pack.write_json(output / (name + ".json"), data)


if __name__ == "__main__":
    main()
