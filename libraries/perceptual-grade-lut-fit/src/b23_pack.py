"""Build same-scene B23 comparisons and resolve the two blind score sheets."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from random import Random

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

from . import b20_pack, b21_selection
from .b21_pack import fingerprint


ALTERNATIVES = ("firm", "soft")


def read(path):
    return json.loads(path.read_text())


def inventory(args):
    pins = read(args.corpus)["frames"]
    sources, common = {}, None
    for path in args.recipe:
        info = read(path)
        name = info.pop("source")
        if name in sources or any(info[k] != pins[name][k] for k in ("sha256", "cohort")):
            raise ValueError(f"Unexpected or duplicate B23 frame {name}")
        shared = {k: info.pop(k) for k in ("pipeline", "screen", "settings")}
        if common is not None and shared != common:
            raise ValueError(f"Inconsistent B23 renderer at {name}")
        common = shared
        sources[name] = dict(info, url=pins[name]["url"], fresh=name in args.fresh)
    if sources.keys() != pins.keys() or len({s["sha256"] for s in sources.values()}) != 100:
        raise ValueError("Expected the complete 100-photograph B22 corpus")
    common["pipeline"].update(grade_sha256=b20_pack.digest(args.grade), opendrt_sha256=b20_pack.digest(args.opendrt))
    pool = dict(**common, sources=sources)
    return dict(pool, pool_id=fingerprint(pool))


def select(pool):
    """Reserve unfiltered frames first, then assign five distinct screened scenes per view."""
    from scipy.optimize import linear_sum_assignment

    views = sorted(pool["pipeline"]["views"])
    sources = pool["sources"]
    # These four draws depend only on source names. Never discard an invisible pair.
    reserve = Random("B23 unfiltered").sample(sorted(sources), len(views))
    selected = [(source, view, "random") for source, view in zip(reserve, views)]
    names = sorted(sources.keys() - set(reserve))
    slots = views * 5
    rng = Random("B23 coverage")

    def score(view, name):
        info = sources[name]
        evidence = info["evidence"][view].values()
        passing = sum(row["evident"] for row in evidence)
        screen = pool["screen"]
        proximity = max(max(row["frame"] / screen["minimum"], row["local"] / screen["local_minimum"])
                        for row in evidence)
        # Maximize the number of distinct qualifying scenes first, then
        # double passes. Fill any shortfall with the closest near misses.
        # Each priority outweighs the next over all 20 assignments.
        priority = 1000 * (passing > 0) + 30 * (passing == 2)
        return priority + (info["fresh"] / 25 if passing else proximity) + rng.random() / 1000

    scores = [[score(view, name) for name in names] for view in slots]
    rows, columns = linear_sum_assignment(scores, maximize=True)
    for i, j in zip(rows, columns):
        group = "screened" if scores[i][j] >= 1000 else "near_threshold"
        selected.append((names[j], slots[i], group))
    return selected


def packet(pool, scenes, number):
    """Keep model names and parameter values exclusively in the reveal key."""
    label = f"B23-round-{number:03d}"
    sources, hashes, renders, pairs, rows = {}, {}, {}, [], []
    for name, scene in scenes.items():
        info = pool["sources"][name]
        sources[name] = {k: v for k, v in info.items() if k not in ("evidence", "jpeg_sha256")}
        for kind, left, right in scene["comparisons"]:
            rows.append(dict(source=name, comparison=kind + "-" + left, roles=(left, right),
                             stimulus=(name, kind, left), kind=kind))

    for index, (row, side, first) in enumerate(b21_selection.schedule(rows, label), 1):
        name = row["source"]
        scene = scenes[name]
        view = scene["view"]
        gamut, _, _, display = pool["pipeline"]["views"][view]
        pair = f"{index:03d}"
        item = dict(pair=pair, first=first, source=name, gamut=gamut, view=display, view_id=view,
                    comparison=row["comparison"], kind=row["kind"], group=scene["group"], roles={})
        for key, role in zip((side, "B" if side == "A" else "A"), row["roles"]):
            item[key] = scene["settings"][role]
            item["roles"][key] = role
            request = f"{view}-{role}"
            digest = scene["jpeg_sha256"][request]
            renders.setdefault(name, {})[request] = digest
            hashes[f"{pair}-{key}.jpg"] = digest
        pairs.append(item)
    manifest = dict(study="B23", label=label, round=number, pool_id=pool["pool_id"], sources=sources,
                    pipeline=pool["pipeline"], screen=pool["screen"], jpeg_sha256=hashes)
    return dict(manifest=manifest, pairs=pairs, renders=renders, study_id=fingerprint([manifest, pairs]))


def first_round(pool):
    selected = select(pool)
    scenes = {
        source: dict(view=view, group=group, settings=pool["settings"],
                     jpeg_sha256=pool["sources"][source]["jpeg_sha256"],
                     comparisons=[("fixed", role, "reference") for role in ALTERNATIVES])
        for source, view, group in selected
    }

    def coverage(rows):
        counts = Counter()
        for name, view in rows:
            flags = pool["sources"][name]["evidence"][view]
            counts["scene_views"] += 1
            counts["both"] += all(v["evident"] for v in flags.values())
            for role in ALTERNATIVES:
                counts[role] += flags[role]["evident"]
        counts["pairs"] = 2 * counts["scene_views"]
        counts["evident"] = counts["firm"] + counts["soft"]
        return counts

    summary = dict(
        sources=len(pool["sources"]),
        screened=coverage((n, v) for n, info in pool["sources"].items() for v in info["evidence"]),
        by_view={v: coverage((n, v) for n in pool["sources"]) for v in pool["pipeline"]["views"]},
        review=coverage((n, v) for n, v, _ in selected),
        groups={g: coverage((n, v) for n, v, group in selected if g == group)
                for g in ("random", "screened", "near_threshold")},
        eligible_scenes=sum(any(row["evident"] for view in info["evidence"].values() for row in view.values())
                            for info in pool["sources"].values()),
        fresh=sum(pool["sources"][n]["fresh"] for n in scenes),
        views=Counter(v for _, v, _ in selected),
    )
    return packet(pool, scenes, 1), summary


def resolve(delivery, scores):
    """Resolve all choices by study and pair ID, retaining the original notes and side."""
    if scores["study_id"] != delivery["study_id"]:
        raise ValueError("B23 score sheet belongs to another packet")
    rows = {row["pair"]: row for row in scores["scores"]}
    if len(rows) != len(scores["scores"]) or rows.keys() != {p["pair"] for p in delivery["pairs"]}:
        raise ValueError("B23 requires one judgment per pair")
    result = {}
    for item in delivery["pairs"]:
        row = rows[item["pair"]]
        choice, notes = row["choice"], row["notes"]
        if choice not in ("A", "B", "Tie", "Same", "Neither") or not isinstance(notes, str):
            raise ValueError(f"Invalid or missing judgment for {item['pair']}")
        scene = result.setdefault(item["source"], dict(view=item["view_id"], group=item["group"], votes={}))
        scene["votes"][item["comparison"]] = dict(pair=item["pair"], sides=item["roles"], choice=choice,
                                                  result=item["roles"].get(choice, choice), notes=notes)
    return result


def requests(judgments):
    jobs = {}
    for name, scene in judgments.items():
        winners = [role for role in ALTERNATIVES if scene["votes"]["fixed-" + role]["result"] == role]
        if winners:
            jobs[name] = dict(view=scene["view"], group=scene["group"], winners=winners)
    return jobs


def second_round(pool, jobs, recipes):
    """Reblind every original preference regardless of the matched residual."""
    scenes, fits = {}, {}
    for recipe in recipes:
        name = recipe["source"]
        if name in scenes or name not in jobs:
            raise ValueError(f"Unexpected match for {name}")
        job = jobs[name]
        view = job["view"]
        winners = job["winners"]
        if recipe["view"] != view or set(recipe["matches"]) != set(winners):
            raise ValueError(f"Wrong B23 match for {name}")
        for role in ["reference", *winners]:
            key = f"{view}-{role}"
            if (recipe["jpeg_sha256"][key] != pool["sources"][name]["jpeg_sha256"][key] or
                    recipe["settings"][role] != pool["settings"][role]):
                raise ValueError(f"Round 2 failed to reproduce {name} {role}")
        comparisons = []
        for role in winners:
            fit = recipe["matches"][role]
            expected = dict(pool["settings"]["reference"], strength=fit["strength"], knee=fit["knee"])
            if not 0 <= fit["mse"] <= fit["original_mse"] or recipe["settings"][role + "_match"] != expected:
                raise ValueError(f"Invalid B22 match for {name} {role}")
            comparisons.extend([("repeat", role, "reference"), ("matched", role, role + "_match")])
        if len(winners) == 2:
            comparisons.append(("direct", "firm", "soft"))
        scenes[name] = dict(recipe, group=job["group"], comparisons=comparisons)
        fits[name] = recipe["matches"]
    if scenes.keys() != jobs.keys():
        raise ValueError("Missing B23 scene matches")
    return packet(pool, scenes, 2), fits


def report(first, fits, followup):
    """A repeated preference must also survive the same-scene B22 match."""
    if followup and followup.keys() != fits.keys():
        raise ValueError("Incomplete B23 follow-up")
    pending = bool(fits) and not followup
    scenes = {}
    for name, row in first.items():
        confirmed = []
        votes = dict(row["votes"])
        if name in followup:
            votes.update(followup[name]["votes"])
            for role in fits[name]:
                if all(votes[kind + "-" + role]["result"] == role for kind in ("fixed", "repeat", "matched")):
                    confirmed.append(role)
        scenes[name] = dict(row, votes=votes, fits=fits.get(name, {}),
                            confirmed=None if pending and name in fits else confirmed)
    counts = {}
    for row in scenes.values():
        for key, vote in row["votes"].items():
            counts.setdefault(key, Counter())[vote["result"]] += 1
    return dict(status="awaiting_round_2" if pending else "complete",
                scenes=scenes, counts=counts, matched_scenes=len(fits),
                confirmed_scenes=None if pending else sum(bool(r["confirmed"]) for r in scenes.values()),
                confirmed_by_role=None if pending else Counter(role for row in scenes.values() for role in row["confirmed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "resolve", "match", "report"))
    for key in ("corpus", "grade", "opendrt", "output-dir", "inventory", "selection", "scores",
                "requests", "judgments", "fits"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--recipe", type=Path, action="append")
    parser.add_argument("--fresh", action="append")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "screen":
        pool = inventory(args)
        selection, summary = first_round(pool)
        files = dict(inventory=pool, selection=selection, summary=summary)
    elif args.mode == "resolve":
        judgments = resolve(read(args.selection), read(args.scores))
        files = dict(judgments=judgments, requests=requests(judgments))
    elif args.mode == "match":
        recipes = (read(path / "match.json") for path in args.recipe if (path / "match.json").is_file())
        selection, fits = second_round(read(args.inventory), read(args.requests), recipes)
        files = dict(selection=selection, fits=fits)
    else:
        judgments, fits = read(args.judgments), read(args.fits)
        followup = resolve(read(args.selection), read(args.scores)) if args.scores else {}
        files = dict(analysis=report(judgments, fits, followup))
    for name, data in files.items():
        b20_pack.write_json(output / (name + ".json"), data)


if __name__ == "__main__":
    main()
