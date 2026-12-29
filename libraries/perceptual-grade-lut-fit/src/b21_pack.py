"""Freeze the B21 inventory, reconstruct prior score keys and deliver one blind round."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

from . import b20_pack, b21_selection as selection


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze(recipes, binaries, ray_audit, output):
    sources, common = {}, None
    for path in recipes:
        source = json.loads(path.read_text())
        name = source.pop("source")
        if name in sources:
            raise ValueError(f"Repeated B21 source {name}")
        metadata = {key: source.pop(key) for key in (
            "pipeline", "settings", "comparisons", "unmatched", "screen",
        )}
        if common is not None and metadata != common:
            raise ValueError(f"Mixed B21 render or comparison settings at {name}")
        common = metadata
        sources[name] = source
    if not 80 <= len(sources) <= 100 or len({s["sha256"] for s in sources.values()}) != len(sources):
        raise ValueError("Expected 80–100 distinct original EXRs")
    common["pipeline"]["sha256"] = {name: b20_pack.digest(path) for name, path in binaries.items()}
    inventory = dict(**common, sources=sources, reserved=selection.holdout(sources),
                     ray_audit=json.loads(ray_audit.read_text()))
    inventory["pool_id"] = fingerprint(inventory)
    (output / "inventory.json").write_text(json.dumps(inventory, sort_keys=True, separators=(",", ":")) + "\n")
    b20_pack.write_json(output / "unmatched.json", inventory["unmatched"])


def candidates(pool):
    """Expand the compact per-view evidence lists without reprocessing a JPEG."""
    for source, info in sorted(pool["sources"].items()):
        for view, index, fraction, local in info["evidence"]:
            row = pool["comparisons"][index]
            if view not in pool["pipeline"]["views"]:
                raise ValueError(f"Unknown view {view}")
            images = sorted(info["jpeg_sha256"][f"{view}-{role}"] for role in row["roles"])
            if images[0] == images[1]:
                raise ValueError("A qualifying pair cannot contain identical JPEGs")
            yield dict(row, source=source, cohort=info["cohort"], view=view, frame_fraction=fraction,
                       stimulus=fingerprint(images),
                       local_fraction=local, candidate=f"{source}/{view}/{index}")


def packet(pool, rows, number, final):
    """Construct the exact same key for a new packet or a returned score sheet."""
    label = f"B21-round-{number:03d}"
    renders, sources, hashes, pairs = {}, {}, {}, []
    for i, (row, variant, first) in enumerate(selection.schedule(rows, label), 1):
        source, name = row["source"], row["view"]
        src = pool["sources"][source]
        sources[source] = {k: v for k, v in src.items() if k not in ("evidence", "jpeg_sha256")}
        pair = f"{i:03d}"
        gamut, _, _, display = pool["pipeline"]["views"][name]
        item = dict(pair=pair, first=first, source=source, view=display, view_id=name, gamut=gamut,
                    comparison=row["comparison"], candidate=row["candidate"], preset=row["preset"],
                    variant_side=variant, screen={k: row[k] for k in ("frame_fraction", "local_fraction")})
        for side, role in zip((variant, "B" if variant == "A" else "A"), row["roles"], strict=True):
            item[side] = pool["settings"][role]
            key = f"{name}-{role}"
            digest = src["jpeg_sha256"][key]
            renders.setdefault(source, {})[key] = digest
            hashes[f"{pair}-{side}.jpg"] = digest
        pairs.append(item)
    manifest = dict(study="B21", label=label, pool_id=pool["pool_id"], round=number, final=final,
                    sources=sources, jpeg_sha256=hashes, pipeline=pool["pipeline"], screen=pool["screen"])
    return dict(manifest=manifest, pairs=pairs, renders=renders, study_id=fingerprint([manifest, pairs]))


def resolve(data, chosen, delivery):
    if data["study_id"] != delivery["study_id"]:
        raise ValueError("Scores are from a different B21 round, pool or final selection")
    key = {p["pair"]: p for p in delivery["pairs"]}
    scores = {r["pair"]: r for r in data["scores"]}
    if len(scores) != len(data["scores"]) or scores.keys() != key.keys():
        raise ValueError("Scores must identify every pair exactly once")
    lookup = {r["candidate"]: r for r in chosen}
    result = []
    for number, item in key.items():
        score = scores[number]
        choice, notes = score["choice"], score["notes"]
        if choice not in ("A", "B", "Same", "Neither") or not isinstance(notes, str):
            raise ValueError(f"Missing or invalid judgment for {number}")
        if choice in ("A", "B"):
            choice = "left" if choice == item["variant_side"] else "right"
        result.append(dict(lookup[item["candidate"]], choice=choice, notes=notes,
                           variant_side=item["variant_side"], first=item["first"],
                           round=delivery["manifest"]["round"], pair=number))
    return result


def feedback(pool, history, output):
    """Keep reviewer references to A and B interpretable after unblinding."""
    feedback = []
    for row in history:
        if not row["notes"] and row["choice"] != "Neither":
            continue
        roles = row["roles"] if row["variant_side"] == "A" else row["roles"][::-1]
        choice = row["choice"]
        if choice in ("left", "right"):
            choice = row["variant_side"] if choice == "left" else ("B" if row["variant_side"] == "A" else "A")
        feedback.append(dict(round=row["round"], pair=row["pair"], title=pool["sources"][row["source"]]["title"],
                             source=row["source"], view=row["view"], choice=choice, notes=row["notes"],
                             A=pool["settings"][roles[0]], B=pool["settings"][roles[1]]))
    b20_pack.write_json(output / "feedback.json", feedback)


def coverage(pool, rows, chosen, output):
    """Record how many cases survived each step, including empty groups."""
    groups = Counter(c["comparison"] for c in pool["comparisons"])
    by_name = Counter(r["comparison"] for r in rows)
    chosen_counts = Counter(r["comparison"] for r in chosen)
    views = pool["pipeline"]["views"]
    reserved = set(pool["reserved"])
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("comparison", "screened", "qualifying", "development_scenes", "round_pairs"))
        for name, count in sorted(groups.items()):
            scenes = {r["source"] for r in rows if r["comparison"] == name} - reserved
            table.writerow((name, count * len(views) * len(pool["sources"]), by_name[name],
                            len(scenes), chosen_counts[name]))
    with (output / "sources.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("source", "cohort", "reserved", "view", "screened", "qualifying", "round_pairs"))
        eligible = Counter((r["source"], r["view"]) for r in rows)
        drawn = Counter((r["source"], r["view"]) for r in chosen)
        for source, info in pool["sources"].items():
            for view in views:
                table.writerow((source, info["cohort"], source in reserved, view, len(pool["comparisons"]),
                                eligible[source, view], drawn[source, view]))
    # Count a direct matchup even if it also answered a controlled question.
    def matchup(row):
        return tuple(sorted(row["designs"]))

    with (output / "designs.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("design_a", "design_b", "screened", "qualifying", "development_scenes",
                        "reserve_scenes", "round_pairs"))
        matches = Counter(matchup(c) for c in pool["comparisons"] if c["head_to_head"])
        eligible = Counter()
        scenes = {key: set() for key in matches}
        for row in rows:
            if row["head_to_head"]:
                key = matchup(row)
                eligible[key] += 1
                scenes[key].add(row["source"])
        drawn = Counter(matchup(r) for r in chosen if r["head_to_head"])
        for key, count in sorted(matches.items()):
            table.writerow((*key, count * len(views) * len(pool["sources"]), eligible[key],
                            len(scenes[key] - reserved), len(scenes[key] & reserved), drawn[key]))
    counts = dict(sources=len(pool["sources"]), reserved=len(reserved), settings=len(pool["settings"]),
                  comparisons_per_view=len(pool["comparisons"]), unmatched=len(pool["unmatched"]),
                  screened=len(pool["sources"]) * len(views) * len(pool["comparisons"]),
                  eligible=len(rows), distinct_pairs=len({r["stimulus"] for r in rows}),
                  eligible_scenes=len({r["source"] for r in rows}),
                  round_pairs=len(chosen), round_scenes=len({r["source"] for r in chosen}),
                  eligible_development_scenes=len({r["source"] for r in rows} - reserved),
                  eligible_reserve_scenes=len({r["source"] for r in rows} & reserved),
                  direct_matchups=len(matches), eligible_matchups=len(eligible),
                  round_designs=len({d for r in chosen for d in r["designs"]} - {"off"}),
                  round_density_controls=sum("-density-" in r["comparison"] for r in chosen),
                  round_geometry=sum("geometry" in r["comparison"] for r in chosen),
                  round_local_only=sum(r["frame_fraction"] < pool["screen"]["minimum"] for r in chosen))
    counts["round_directions"] = {
        name: Counter(str(r["density"]) for r in chosen if r["comparison"] == name)
        for name in groups if name.endswith("-geometry") or "-density-" in name
    }
    for gamut in ("rec709", "ap1"):
        fractions = [src["outside_fraction"][gamut] for src in pool["sources"].values()]
        counts[gamut + "_outside_frames"] = {str(f): sum(x > f for x in fractions) for f in (0., .001, .01)}
    for key in ("view", "cohort", "preset", "density"):
        counts["round_" + key] = Counter(str(r[key]) for r in chosen)
    b20_pack.write_json(output / "summary.json", counts)


def plan(pool, scores, final_round, output):
    history = []
    rows = list(candidates(pool))
    if len(rows) != len({r["candidate"] for r in rows}):
        raise ValueError("Duplicate B21 candidate")
    if final_round is not None and not 2 <= final_round <= len(scores) + 1:
        raise ValueError("Choose the next unscored round as the final, or keep the previous final number")
    for number, path in enumerate(scores, 1):
        if path.name != f"B21-round-{number:03d}-scores.json":
            raise ValueError(f"Expected the scores for B21 round {number:03d}")
        final = final_round == number
        chosen = selection.select(rows, pool["reserved"], history, final)
        history.extend(resolve(json.loads(path.read_text()), chosen, packet(pool, chosen, number, final)))
    analysis = selection.report(history)
    b20_pack.write_json(output / "judgments.json", history)
    feedback(pool, history, output)
    number = len(scores) + 1
    final = final_round == number
    chosen = [] if analysis["final_verdict"] else selection.select(rows, pool["reserved"], history, final)
    if final and len(analysis["finalists"]) != 2:
        raise ValueError("Need two supported finalists before using the reserve")
    if final and not chosen:
        analysis["final_verdict"] = dict(status="tie", winner=None,
                                         criterion="No visible finalist pair on any reserved scene.")
    b20_pack.write_json(output / "analysis.json", analysis)
    coverage(pool, rows, chosen, output)
    delivery = packet(pool, chosen, number, final)
    b20_pack.write_json(output / "selection.json", delivery)


def package(delivery, static, replays, output):
    if not delivery["pairs"]:
        if delivery["manifest"]["study"] == "B23":
            raise ValueError("No preferred alternatives need a follow-up. Consult b23-report[analysis].")
        raise ValueError("No eligible unseen pairs remain for this round. Consult b21-round[analysis].")
    images = {p.stem: p for directory in replays for p in directory.glob("*.jpg")}
    manifest = delivery["manifest"]
    if set(images) != set(manifest["jpeg_sha256"].values()):
        raise ValueError("Replay did not cover exactly the selected renditions")
    (output / "pairs").mkdir(parents=True)
    for filename, digest in manifest["jpeg_sha256"].items():
        if b20_pack.digest(images[digest]) != digest:
            raise ValueError(f"Image checksum mismatch at {filename}")
        copyfile(images[digest], output / "pairs" / filename)
    b20_pack.write_review(output, static, manifest, delivery["pairs"], label=manifest["label"])
    if json.loads((output / "reveal/key.json").read_text())["study_id"] != delivery["study_id"]:
        raise ValueError("Mismatched generated review identity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "select", "package"))
    for name in ("static", "inventory", "selection", "output-dir", "b16", "b17", "b18", "opendrt", "ray-audit"):
        parser.add_argument("--" + name, type=Path)
    for name in ("scores", "recipe", "replay"):
        parser.add_argument("--" + name, type=Path, action="append", default=[])
    parser.add_argument("--final-round", type=int)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        binaries = {name: getattr(args, name) for name in ("b16", "b17", "b18", "opendrt")}
        freeze(args.recipe, binaries, args.ray_audit, output)
    elif args.mode == "select":
        plan(json.loads(args.inventory.read_text()), args.scores, args.final_round, output)
    else:
        package(json.loads(args.selection.read_text()), args.static, args.replay, output)


if __name__ == "__main__":
    main()
