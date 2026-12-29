"""Screen matched B27 Density pairs, assemble a blind review and resolve its scores."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from . import b20_pack, b21_pack, b21_selection


LABEL = "B27-round-001"
LAWS = ("relative", "absolute")
DENSITIES = (-.4, -.2, .2, .4)
VIEWS = ("ACES", "AgX", "Khronos", "OpenDRT")
LIMIT = 64


def read(path):
    return json.loads(path.read_text())


def inventory(args):
    pins = read(args.corpus)["frames"]
    sources, common = {}, None
    for path in args.recipe:
        info = read(path)
        name = info.pop("source")
        if name in sources or name not in pins or any(info[k] != pins[name][k] for k in ("sha256", "cohort")):
            raise ValueError(f"Unexpected or duplicate B27 photograph {name}")
        shared = {k: info.pop(k) for k in ("pipeline", "screen", "settings")}
        if common is not None and shared != common:
            raise ValueError(f"Inconsistent B27 renderer at {name}")
        common = shared
        sources[name] = dict(info, url=pins[name]["url"])
    if sources.keys() != pins.keys() or len({s["sha256"] for s in sources.values()}) != 100:
        raise ValueError("Expected the complete 100-photograph B22 corpus")
    common["pipeline"].update(grade_sha256=b20_pack.digest(args.grade), lut_sha256=b20_pack.digest(args.lut),
                              opendrt_sha256=b20_pack.digest(args.opendrt))
    pool = dict(**common, sources=sources)
    return dict(pool, pool_id=b21_pack.fingerprint(pool))


def candidates(pool):
    """Validate all 1,600 comparisons before admitting only visible, matched pairs."""
    settings = pool["settings"]
    roles = {(v["density"], v["law"]): k for k, v in settings.items()}
    if (len(settings) != 8 or roles.keys() != {(d, law) for d in DENSITIES for law in LAWS}
            or any(s["strength"] != .72 or s["knee"] != .55 for s in settings.values())):
        raise ValueError("B27 requires both laws at the four matched everyday Density settings")
    if pool["pipeline"]["views"].keys() != set(VIEWS):
        raise ValueError("Expected the four SDR viewing paths")
    screen = pool["screen"]
    for source, info in sorted(pool["sources"].items()):
        hashes = info["jpeg_sha256"]
        if hashes.keys() != {f"{view}-{key}" for view in VIEWS for key in settings}:
            raise ValueError(f"Unexpected set of rendered JPEGs for {source}")
        for view in VIEWS:
            for d in DENSITIES:
                row = info["evidence"][view][str(d)]
                frame, local = row["frame"], row["local"]
                if not (0 <= frame <= 1 and 0 <= local <= 1):
                    raise ValueError("Invalid B27 visibility fractions")
                evident = frame >= screen["minimum"] or local >= screen["local_minimum"]
                if row["evident"] != evident:
                    raise ValueError("Inconsistent B27 visibility decision")
                if not evident:
                    continue
                keys = [roles[d, law] for law in LAWS]
                images = sorted(hashes[f"{view}-{key}"] for key in keys)
                if images[0] == images[1]:
                    raise ValueError("Identical JPEGs cannot pass the visibility screen")
                yield dict(source=source, view=view, density=d, roles=keys, comparison=f"{view}/{d}",
                           stimulus=b21_pack.fingerprint(images))


def select(rows):
    """Give each view and Density four turns, redistributing empty turns without padding."""
    rng = Random(LABEL + "/coverage")
    remaining = list(rows)
    rng.shuffle(remaining)
    chosen, used = [], set()
    counts, seen = Counter(), defaultdict(set)
    while remaining and len(chosen) < LIMIT:
        groups = defaultdict(list)
        for row in remaining:
            previous = seen[row["source"]]
            direction = row["view"], row["density"] > 0
            if len(previous) < 2 and direction not in previous and row["stimulus"] not in used:
                groups[row["comparison"]].append(row)
        if not groups:
            break
        # Serve scarce strata first at each level. Use a second shot of a
        # scene only when the current stratum has no fresh alternatives.
        group = min(groups, key=lambda g: (counts[g], len(groups[g])))
        pick = min(groups[group], key=lambda r: len(seen[r["source"]]))
        counts[group] += 1
        seen[pick["source"]].add((pick["view"], pick["density"] > 0))
        used.add(pick["stimulus"])
        chosen.append(pick)
        remaining = [row for group in groups.values() for row in group if row is not pick]
    return chosen


def schedule(chosen):
    """Balance the first law as well as the A/B labels within the blind round."""
    rows = list(b21_selection.schedule(chosen, LABEL))
    # Independent coin flips for variant side and first side can still favor
    # one law. Swap starts on complementary A/B assignments in the same
    # stratum, preserving both original label counts and all repeat spacing.
    excess = sum(1 if side == first else -1 for _, side, first in rows)
    majority = excess > 0
    pending = defaultdict(list)
    for i, (row, side, first) in enumerate(rows):
        if abs(excess) <= 2:
            break
        if (side == first) != majority:
            continue
        group = row["comparison"]
        other = "B" if side == "A" else "A"
        if not pending[group, other]:
            pending[group, side].append(i)
            continue
        j = pending[group, other].pop()
        previous, _, start = rows[j]
        rows[j] = previous, other, first
        rows[i] = row, side, start
        excess += -4 if majority else 4
    return rows


def packet(pool, chosen):
    renders, sources, hashes, pairs = {}, {}, {}, []
    for index, (row, side, first) in enumerate(schedule(chosen), 1):
        name, view, d = row["source"], row["view"], row["density"]
        info = pool["sources"][name]
        sources[name] = {k: v for k, v in info.items() if k not in ("evidence", "jpeg_sha256")}
        gamut, _, _, display = pool["pipeline"]["views"][view]
        pair = f"{index:03d}"
        item = dict(pair=pair, source=name, first=first, gamut=gamut, view_id=view, view=display, density=d,
                    comparison=row["comparison"], screen=info["evidence"][view][str(d)])
        for key, role in zip((side, "B" if side == "A" else "A"), row["roles"], strict=True):
            item[key] = pool["settings"][role]
            request = f"{view}-{role}"
            digest = info["jpeg_sha256"][request]
            renders.setdefault(name, {})[request] = digest
            hashes[f"{pair}-{key}.jpg"] = digest
        pairs.append(item)
    manifest = dict(study="B27", label=LABEL, round=1, pool_id=pool["pool_id"], sources=sources,
                    pipeline=pool["pipeline"], screen=pool["screen"], jpeg_sha256=hashes)
    return dict(manifest=manifest, pairs=pairs, renders=renders, study_id=b21_pack.fingerprint([manifest, pairs]))


def review(pool):
    rows = list(candidates(pool))
    chosen = select(rows)
    counts = Counter(r["comparison"] for r in rows)
    selected = Counter(r["comparison"] for r in chosen)
    coverage = {key: dict(evident=counts[key], selected=selected[key])
                for key in (f"{v}/{d}" for v in VIEWS for d in DENSITIES)}
    summary = dict(sources=len(pool["sources"]), screened=len(coverage) * len(pool["sources"]), evident=len(rows),
                   distinct_pairs=len({r["stimulus"] for r in rows}), eligible_scenes=len({r["source"] for r in rows}),
                   review_pairs=len(chosen), review_scenes=len({r["source"] for r in chosen}), by_view_density=coverage)
    return packet(pool, chosen), summary


def package(delivery, static, replays, output):
    if not delivery["pairs"]:
        raise ValueError("No B27 pairs passed the visibility screen")
    # Keep both the answer key and the source manifest outside the site
    # and archives. The inventory action publishes them separately.
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        b21_pack.package(delivery, static, replays, stage)
        for name in ("index.html", "README.md", "scores.csv", "pairs"):
            (stage / name).rename(output / name)


def resolve(delivery, scores):
    if scores["study_id"] != delivery["study_id"]:
        raise ValueError("B27 scores belong to a different study")
    rows = {r["pair"]: r for r in scores["scores"]}
    if len(rows) != len(scores["scores"]) or rows.keys() != {p["pair"] for p in delivery["pairs"]}:
        raise ValueError("Expected one score for every pair")
    judgments = []
    for item in delivery["pairs"]:
        row = rows[item["pair"]]
        choice = row.get("choice")
        if choice not in ("A", "B", "Same", "Tie", "Neither") or not isinstance(row.get("notes"), str):
            raise ValueError(f"Missing or invalid judgment for {item['pair']}")
        result = item[choice]["law"] if choice in ("A", "B") else choice
        judgments.append(dict(item, choice=choice, result=result, notes=row["notes"]))
    return judgments


def tally(rows):
    """Each photograph contributes a total weight of one within each breakdown."""
    counts = Counter(r["source"] for r in rows)
    outcomes = (*LAWS, "Tie", "Same", "Neither")
    raw = Counter(r["result"] for r in rows)
    weighted = Counter()
    for row in rows:
        weighted[row["result"]] += 1 / counts[row["source"]]
    return dict(pairs=len(rows), scenes=len(counts), judgments={k: raw[k] for k in outcomes},
                scene_weighted={k: weighted[k] for k in outcomes})


def report(judgments):
    def groups(key):
        result = defaultdict(list)
        for row in judgments:
            result[key(row)].append(row)
        return {k: tally(v) for k, v in result.items()}

    return dict(overall=tally(judgments), by_view=groups(lambda r: r["view_id"]),
                by_direction=groups(lambda r: "positive" if r["density"] > 0 else "negative"),
                by_magnitude=groups(lambda r: str(abs(r["density"]))),
                by_density=groups(lambda r: str(r["density"])),
                by_view_density=groups(lambda r: f"{r['view_id']}/{r['density']}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "package", "report"))
    for key in ("corpus", "grade", "lut", "opendrt", "output-dir", "static", "selection", "scores"):
        parser.add_argument("--" + key, type=Path)
    for key in ("recipe", "replay"):
        parser.add_argument("--" + key, type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "screen":
        pool = inventory(args)
        delivery, summary = review(pool)
        files = dict(inventory=pool, selection=delivery, summary=summary)
        (output / "reveal").mkdir()
        study = delivery["study_id"]
        files["reveal/key"] = dict(study_id=study, pairs=delivery["pairs"])
        files["reveal/manifest"] = dict(study_id=study, **delivery["manifest"])
    elif args.mode == "package":
        package(read(args.selection), args.static, args.replay, output)
        return
    else:
        judgments = resolve(read(args.selection), read(args.scores))
        files = dict(judgments=judgments, analysis=report(judgments))
    for name, data in files.items():
        b20_pack.write_json(output / (name + ".json"), data)


if __name__ == "__main__":
    main()
