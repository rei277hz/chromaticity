"""Private, balanced three-way trial assignment and anonymous static site packaging."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import os
from pathlib import Path
from random import Random

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import jmh_blind as blind, pg_hk_select as selection


BLOCK = 32


def choose(shortlist, manifests, design):
    edits = list(design.edits())
    candidates = defaultdict(list)
    if manifests.keys() != shortlist["selected"].keys():
        raise ValueError("Incomplete native render set")
    for name, row in manifests.items():
        slot = shortlist["selected"][name]["slot"]
        if row["edit"] != edits[slot]:
            raise ValueError("Mismatched native edit")
        if row["levels"]["2"]["baseline"]["evident"]:
            candidates[slot].append(name)
    chosen = {}
    for slot, edit in enumerate(edits):
        if not candidates[slot]:
            raise ValueError(f"No visible native edit for {edit['instruction']}")
        def priority(name):
            # For typical photographs, only the baseline Large vs Original
            # screen may veto the preselected order.
            strong = edit["cohort"] == "strong"
            score = selection.strength(manifests[name]["levels"]["2"]) if strong else 0.
            return -score, shortlist["selected"][name]["rank"], name
        chosen[slot] = min(candidates[slot], key=priority)
    return chosen


def _layouts(rows, phases, rng, design):
    # Shuffle each four-photo cell independently. Retain the joint balance
    # of model side and starting side in each block. Avoid tying a particular
    # layout to one transform or direction across the six cells.
    codes = list(product((0, 1), "AB"))
    cells = [[r["slot"] for r in rows if (r["group"], r["cohort"]) == cell]
             for cell in product(design.GROUPS, design.COHORTS)]
    for _ in range(50000):
        layout = {}
        for cell in cells:
            rng.shuffle(codes)
            layout.update(zip(cell, codes, strict=True))
        if max(Counter((phases[s], c) for s, c in layout.items()).values()) > 2:
            continue
        if any(len({layout[r["slot"]] for r in rows if r[field] == value}) < 4
               for field in ("look", "direction") for value in {r[field] for r in rows}):
            continue
        return layout
    raise ValueError("Unable to balance placements")


def _assignments(rng, design):
    # A Latin rotation puts every pairing in every block eight times.
    # Within each group/cohort the four slots realize all combinations
    # of model side and first side for each pairing.
    rows = list(design.edits())
    phases, checks = {}, {}
    sign = rng.randrange(2)
    for cohort, view in product(design.COHORTS, design.VIEWS):
        repeat_sign = ("increase", "decrease")[sign ^ design.COHORTS.index(cohort) ^ design.VIEWS.index(view)]
        for e in rows:
            if (e["cohort"], e["look"]) != (cohort, view):
                continue
            slot = e["slot"]
            index = 2 * design.VIEWS.index(view) + int(e["direction"] == "increase")
            phase = (design.GROUPS.index(e["group"]) + design.COHORTS.index(cohort) + index) % 3
            phases[slot] = phase
            checks[slot] = "repeat" if e["direction"] == repeat_sign else "identical"

    rotations = list(design.PAIRS)
    rng.shuffle(rotations)
    blocks = [[] for _ in range(3)]
    for p, pair in enumerate(rotations):
        layouts = _layouts(rows, phases, rng, design)
        for slot, (flip, first) in layouts.items():
            block = (p - phases[slot]) % 3
            blocks[block].append(dict(slot=slot, kind="primary", A=pair[flip], B=pair[1-flip],
                                      first=first, comparison="/".join(pair)))

    # Each photograph supplies one extra check. Duplicate one pairing
    # in another block with both labels swapped, or present the same
    # edited image on both sides at both strengths.
    for phase in range(3):
        slots = [slot for slot in phases if phases[slot] == phase]
        repeat = [s for s in slots if checks[s] == "repeat"]
        identical = [s for s in slots if checks[s] == "identical"]
        rng.shuffle(repeat)
        rng.shuffle(identical)
        for i, (s, t) in enumerate(zip(repeat, identical, strict=True)):
            block = (phase + i) % 3
            source = next(r for r in blocks[(block-1) % 3] if r["slot"] == s and r["kind"] == "primary")
            blocks[block].append(dict(source, kind="repeat", A=source["B"], B=source["A"]))
            law = design.LAWS[(phase-i) % 3]
            blocks[block].append(dict(slot=t, kind="identical", A=law, B=law,
                                      first="B" if source["first"] == "A" else "A", comparison="identical"))
    return blocks


def schedule(design):
    rng = Random(design.LABEL + "/order")
    blocks = _assignments(rng, design)
    last, seen, order = {}, {}, []
    for block, rows in enumerate(blocks, 1):
        # Keep doubles far apart in the block. Retry only the ordering,
        # without touching the assigned photos, variants or sides.
        for _ in range(10000):
            pending = rows.copy()
            rng.shuffle(pending)
            recent, shown = last.copy(), seen.copy()
            trial = []
            while pending:
                i = len(order) + len(trial)
                def allowed(r):
                    slot = r["slot"]
                    if i - recent.get(slot, -BLOCK) < 9:
                        return False
                    return i - shown.get((slot, r["comparison"]), -BLOCK) >= 18
                r = next((r for r in pending if allowed(r)), None)
                if r is None:
                    break
                pending.remove(r)
                recent[r["slot"]] = shown[r["slot"], r["comparison"]] = i
                trial.append(dict(r, block=block, pair=f"{i+1:03d}"))
            if not pending:
                last, seen = recent, shown
                order.extend(trial)
                break
        else:
            raise ValueError("Unable to separate repeated photographs")
    return order


def files(folders):
    result = {}
    for folder in folders:
        for name in blind.read(folder / "result.json"):
            if Path(name).name != name or name in result:
                raise ValueError("Invalid image folder")
            result[name] = folder / name
    return result


def roles(folder, row):
    return {role: folder / (name + ".jpg") for role, name in zip(
        blind.ROLES, ("original", row["A"]+"1", row["A"]+"2", row["B"]+"1", row["B"]+"2"), strict=True)}


def inventory(shortlist, folders, design):
    manifests = selection.merge([f / "result.json" for f in folders])
    sources = choose(shortlist, manifests, design)
    roots = files(folders)
    hashes = {}
    cases = []
    for row in schedule(design):
        source = sources[row["slot"]]
        info = manifests[source]
        images = roles(roots[source], row)
        for path in images.values():
            if path not in hashes:
                hashes[path] = blind.digest(path)
        # Here left/right are anonymous A/B. The private key records
        # model identities separately to avoid publishing trial types.
        case = dict(info["edit"], **{k: v for k, v in row.items() if k != "slot"})
        case.update(source=source, id=row["pair"], left="A",
                    hashes={blind.assignment("A")[r]: hashes[p] for r, p in images.items()})
        cases.append(case)
    key = dict(label=design.LABEL, pairs=cases, study_id=blind.fingerprint([design.LABEL, cases]))
    blind.check_key(key, design.LABEL)
    evidence = {name: manifests[name] for name in sources.values()}
    summary = dict(previews=shortlist["previews"], replayed=len(manifests), photos=len(sources),
                   counts=Counter(r["kind"] for r in cases), visible={})
    for cohort in design.COHORTS:
        group = [r for r in evidence.values() if r["edit"]["cohort"] == cohort]
        summary["visible"][cohort] = {level: sum(d["evident"] for r in group
                                                 for d in r["levels"][level]["differences"].values())
                                       for level in ("1", "2")}
    return key, evidence, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=selection.STUDIES, required=True)
    parser.add_argument("action", choices=("inventory", "package"))
    for name in ("output-dir", "static", "key", "selection"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--shard", type=Path, action="append")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(exist_ok=True, parents=True)
    if args.action == "inventory":
        results = inventory(blind.read(args.selection), args.shard, selection.STUDIES[args.study])
        for name, data in zip(("key", "measurements", "summary"), results, strict=True):
            (output / (name + ".json")).write_text(json.dumps(data, allow_nan=False) + "\n")
    else:
        key = blind.read(args.key)
        def load(folders):
            roots = files(folders)
            return {r["id"]: (r, roles(roots[r["source"]], r)) for r in key["pairs"]}
        blind.package(key, args.static, args.shard, output, label=args.study, load=load)


if __name__ == "__main__":
    main()
