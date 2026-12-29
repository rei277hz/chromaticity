"""Reproducible B21 adaptive rounds and scene-weighted analysis of human votes."""
from collections import Counter, defaultdict
from random import Random


CORE_LIMIT = 96
HOLDOUT_SIZE = 18
PER_SOURCE = 3
PRIORITY = {
    "b18-power-matched", "b18-pivot-matched", "b18-tail-matched",
    "b16-density-lightness", "b16-density-shared", "b16-density-path",
    "b17-density-lightness", "b17-density-shared", "b17-density-path",
}


def holdout(sources):
    """Reserve entire photographs before any pair selection, independent of votes."""
    # These two upstream frames have the same subject against different
    # screens. Keep both in development so a familiar setup cannot reappear
    # in confirmation or cast two votes there.
    ranked = sorted(set(sources) - {
        "ACES_OT_VWG_SampleFrames.0058.exr", "ACES_OT_VWG_SampleFrames.0059.exr",
    })
    if len(ranked) < HOLDOUT_SIZE or len(sources) <= HOLDOUT_SIZE:
        raise ValueError("B21 needs 18 independent reserve frames and a development set")
    # Systematic sampling with a random offset keeps the cohort proportions
    # within one photograph. Spread each cohort over its source gamut range.
    rng = Random("B21 reserved photographs")
    rng.shuffle(ranked)
    ranked.sort(key=lambda name: (
        sources[name]["cohort"], sources[name].get("outside_fraction", {}).get("ap1", 0.),
        sources[name].get("outside_fraction", {}).get("rec709", 0.),
    ))
    offset = rng.randrange(len(ranked))
    return sorted(ranked[(i * len(ranked) + offset) // HOLDOUT_SIZE] for i in range(HOLDOUT_SIZE))


def _identity(row):
    # Distinct settings may display the very same pair of JPEGs. Give a
    # displayed pair one vote, independent of its roles and A/B order.
    return row["stimulus"]


def _head_to_head(row):
    return row.get("head_to_head", row["direct"])


def _question(row):
    if row["direct"]:
        # Give each pair of competing designs its own turn. Otherwise
        # the largest direct comparison sets crowd out rarer challengers.
        return "direct/" + "/".join(sorted(row["designs"]))
    return row["comparison"]


def _groups(rows, field):
    result = defaultdict(list)
    for row in rows:
        result[field(row)].append(row)
    return result


def _by_design(rows):
    # Slider pairs with identical design labels answer a control question
    # but cannot distinguish between designs. Keep them in overall counts.
    results = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        a, b = row["designs"]
        if a == b:
            continue
        for design, side in ((a, "left"), (b, "right")):
            choice = row["choice"]
            if choice in ("left", "right"):
                choice = "wins" if choice == side else "losses"
            results[design][row["source"]][choice] += 1
    designs = {}
    for design, scenes in sorted(results.items()):
        total = sum(scenes.values(), Counter())
        votes = [t["wins"] - t["losses"] for t in scenes.values()]
        wins, losses = sum(v > 0 for v in votes), sum(v < 0 for v in votes)
        designs[design] = dict(wins=total["wins"], losses=total["losses"], same=total["Same"],
                               neither=total["Neither"], scenes=len(votes), scene_wins=wins,
                               scene_losses=losses, scene_ties=len(votes) - wins - losses)
    return designs


def _summary(rows):
    choices = Counter(r["choice"] for r in rows)
    return dict(pairs=len(rows), scenes=len({r["source"] for r in rows}),
                left=choices["left"], right=choices["right"], same=choices["Same"],
                neither=choices["Neither"], by_design=_by_design(rows))


def _leaders(rows):
    # A photograph gets one vote per design. Four neutral scenes damp a
    # perfect record built on only one or two examples. Off is a reference.
    designs = _by_design(r for r in rows if "off" not in r["designs"])

    def rank(name):
        t = designs[name]
        return (-(t["scene_wins"] - t["scene_losses"]) / (t["scenes"] + 4), -t["scenes"], name)

    return sorted((d for d, t in designs.items() if t["wins"] + t["losses"]), key=rank)[:2]


def _breakdown(rows, field):
    return {key: _summary(group) for key, group in sorted(_groups(rows, field).items())}


def _gamut(row):
    return "rec709" if row["view"] in ("Khronos", "AgX") else "ap1"


def _omit(rows, field, measure):
    return {value: measure([r for r in rows if r[field] != value])
            for value in sorted({r[field] for r in rows})}


def _controlled(rows):
    """Pool only questions with the same two alternatives in the same order."""
    def votes(group):
        result = Counter(r["choice"] for r in group)
        scenes = _groups(group, lambda r: r["source"])
        net = [sum((r["choice"] == "left") - (r["choice"] == "right") for r in items)
               for items in scenes.values()]
        return dict(left=result["left"], right=result["right"], same=result["Same"],
                    neither=result["Neither"], scenes=len(net), scene_left=sum(n > 0 for n in net),
                    scene_right=sum(n < 0 for n in net), scene_tie=sum(n == 0 for n in net))

    result = {}
    for suffix, left, right in (
        ("-geometry", "Density ray", "Chroma"),
        ("-density-path", "Shared Path", "Original Lightness"),
        ("-density-lightness", "Original Lightness", "Zero density"),
        ("-density-shared", "Shared Path", "Zero density"),
        ("-compression-vs-off", "Compression", "Off"),
    ):
        sample = [r for r in rows if r["comparison"].endswith(suffix)]
        if not sample:
            continue
        result[suffix[1:]] = dict(left=left, right=right, total=votes(sample))
        for name, field in (
            ("density", lambda r: str(r["density"])),
            ("gamut", _gamut),
            ("density_and_gamut", lambda r: f'{r["density"]}/{_gamut(r)}'),
            ("cohort", lambda r: r["cohort"]),
        ):
            result[suffix[1:]][name] = {key: votes(group) for key, group in _groups(sample, field).items()}
    return result


def _rounds(rows):
    """Separate tests of the previous leaders from the rest of each adaptive round."""
    previous = []
    rounds = {}
    for number, batch in sorted(_groups(rows, lambda r: r["round"]).items()):
        leaders = _leaders(previous)
        focused = [r for r in batch if _head_to_head(r) and set(r["designs"]) == set(leaders)]
        counts = Counter(r["choice"] for r in batch)
        previous.extend(batch)
        rounds[number] = dict(
            pairs=len(batch), scenes=len({r["source"] for r in batch}),
            preferences=counts["left"] + counts["right"], same=counts["Same"], neither=counts["Neither"],
            entering_leaders=leaders, head_to_head=_summary(focused), outgoing_leaders=_leaders(previous),
            controlled=_controlled(batch),
        )
    return rounds


def _verdict(rows, finalists):
    """Decide only between already selected designs on previously unseen scenes."""
    if not rows:
        return None
    if len(finalists) != 2 or any(not _head_to_head(r) or set(r["designs"]) != set(finalists) for r in rows):
        raise ValueError("Holdout votes must compare the two frozen finalists directly")

    def majority(sample):
        for name, data in _by_design(sample).items():
            if 2 * data["scene_wins"] > data["scenes"]:
                return name
        return None

    scenes = _omit(rows, "source", majority)
    views = _omit(rows, "view", majority)
    winner = majority(rows)
    if len(scenes) < 4 or len(views) < 2 or any(v != winner for v in (*scenes.values(), *views.values())):
        winner = None
    return dict(status="preferred" if winner else "tie", winner=winner,
                criterion="Strict majority of scenes, surviving removal of any one scene or view. "
                          "Minimum four scenes and two display views.",
                totals=_summary(rows), scene_votes=_by_design(rows),
                by_scene=_breakdown(rows, lambda r: r["source"]), by_gamut=_breakdown(rows, _gamut),
                by_cohort=_breakdown(rows, lambda r: r["cohort"]),
                by_view=_breakdown(rows, lambda r: r["view"]), drop_one_scene=scenes, drop_one_view=views)


def report(history):
    """Keep all development tabulations and finalist selection blind to holdout votes."""
    history = list(history)
    if len({_identity(r) for r in history}) != len(history):
        raise ValueError("Duplicate B21 judgment")
    if any(r["choice"] not in ("left", "right", "Same", "Neither") for r in history):
        raise ValueError("Unrecognized B21 vote")
    rows = [r for r in history if not r["reserved"]]
    fresh = [r for r in history if r["reserved"]]
    if {r["source"] for r in rows} & {r["source"] for r in fresh}:
        raise ValueError("A holdout scene already appeared during exploration")
    finalists = _leaders(rows)
    annotated = {r["source"] for r in rows if r["notes"] or r["choice"] == "Neither"}
    result = _summary(rows)
    for field in ("source", "view", "cohort", "comparison"):
        key = "scene" if field == "source" else field
        result["by_" + key] = _breakdown(rows, lambda r: r[field])
    result.update(
        by_round=_rounds(rows),
        # Sensitivity check only. All supplied votes count in the actual ranking.
        leaders_without_feedback_scenes=_leaders(r for r in rows if r["source"] not in annotated),
        controlled=_controlled(rows),
        by_gamut=_breakdown(rows, _gamut),
        by_setting=_breakdown(rows, lambda r: "/".join((_question(r), r["preset"], r["variant"],
                                                        str(r["density"])))),
        drop_one_scene=_omit(rows, "source", _leaders), drop_one_view=_omit(rows, "view", _leaders),
        ranking="Development only. Exclude bypass and same-design pairs. Rank by net scene wins "
                "divided by scene count plus four, then scene count and design ID.",
        finalists=finalists, final_verdict=_verdict(fresh, finalists),
    )
    return result


def select(candidates, reserved, history, final=False):
    """Stratified random sampling, then focused follow-ups and a fresh final round."""
    reserved = set(reserved)
    history = list(history)
    previous = {_identity(r) for r in history}
    if any(r["source"] in reserved or r["reserved"] for r in history):
        raise ValueError("The reserved scenes can only be used once, in the final round")
    if len(previous) != len(history):
        raise ValueError("Duplicate B21 judgment")
    rng = Random(f"B21 round after {len(previous)} scores")
    rows = sorted((r for r in candidates if (r["source"] in reserved) == final and
                   _identity(r) not in previous), key=lambda r: r["candidate"])
    rng.shuffle(rows)
    leaders = set(_leaders(history))
    chosen = []
    sources, cohorts, views, presets, used, seen = (Counter() for _ in range(6))
    past = Counter((_question(r), r["source"]) for r in history)

    def take(pool, limit):
        if len(chosen) >= limit:
            return
        # Give scarce comparisons early access to their few eligible scenes.
        # Allocate three turns to each priority group for every two elsewhere.
        groups = _groups(pool, _question if history else lambda r: r["comparison"])
        turns = []
        for name, group in groups.items():
            size = len({r["source"] for r in group})
            step = 2 if name in PRIORITY or "geometry" in name or "matched" in name else 3
            turns.extend((step * i, size, rng.random(), name) for i in range(min(limit, len(group))))
        for _, _, _, name in sorted(turns):
            if len(chosen) >= limit:
                break

            def rank(row):
                source = row["source"]
                graded = row["cohort"] == "ACES graded"
                # For path and capacity questions, do not let a plentiful
                # sign displace the other merely to add another photograph.
                directional = name.endswith("-geometry") or "-density-" in name
                return (
                    used[name, "density", row["density"]] if directional else 0,
                    sources[source], seen[name, source], past[name, source],
                    used[name, "variant", row["variant"]] + used[name, "density", row["density"]],
                    used[name, "view", row["view"]] + used[name, "preset", row["preset"]],
                    views[row["view"]], presets[row["preset"]],
                    cohorts[graded] * (2 if graded else 1), graded,
                )

            available = (r for r in groups[name] if _identity(r) not in previous
                         and sources[r["source"]] < (6 if final else PER_SOURCE)
                         and (final or history or not seen[name, r["source"]]))
            row = min(available, key=rank, default=None)
            if row is None:
                groups[name].clear()
                continue
            chosen.append(dict(row, reserved=final))
            previous.add(_identity(row))
            seen[name, row["source"]] += 1
            sources[row["source"]] += 1
            cohorts[row["cohort"] == "ACES graded"] += 1
            views[row["view"]] += 1
            presets[row["preset"]] += 1
            for key in ("variant", "density", "view", "preset"):
                used[name, key, row[key]] += 1

    direct = [r for r in rows if _head_to_head(r)]
    controlled = [r for r in rows if not r["direct"]]
    head_to_head = [r for r in direct if len(leaders) == 2 and set(r["designs"]) == leaders]
    if final:
        take(head_to_head, CORE_LIMIT)
    elif not history:
        take(controlled, CORE_LIMIT)
        take(direct, CORE_LIMIT)
    else:
        # Reserve a quarter of each follow-up for broad coverage. When a
        # focused pool runs short, fill the remaining slots from fresh cases.
        take(head_to_head, 24)
        take((r for r in direct if len(leaders.intersection(r["designs"])) == 1), 72)
        take(direct, 72)
        take(controlled, CORE_LIMIT)
        take(direct, CORE_LIMIT)
    return chosen


def _labels(counts, rng):
    """Also balance the extra label assigned to each odd-sized question."""
    odd = sum(count % 2 for count in counts.values())
    extras = list("AB" * (odd // 2))
    if odd % 2:
        extras.append(rng.choice("AB"))
    rng.shuffle(extras)
    result = {}
    for name, count in counts.items():
        labels = list("AB" * (count // 2))
        if count % 2:
            labels.append(extras.pop())
        rng.shuffle(labels)
        result[name] = labels
    return result


def schedule(rows, namespace):
    """Yield (case, variant side, first side) with repeat spacing within this packet."""
    shuffled = sorted(rows, key=_identity)
    if not shuffled:
        return
    Random(namespace + "/order").shuffle(shuffled)
    counts = Counter(row["comparison"] for row in shuffled)
    sides = _labels(counts, Random(namespace + "/variant"))
    starts = _labels(counts, Random(namespace + "/first"))

    pending = defaultdict(list)
    for row in shuffled:
        pending[row["source"]].append(row)
    # The most frequent sources need (peak - 1) gaps plus room for
    # their final occurrences. Schedule them first after each cooldown.
    peak = max(map(len, pending.values()))
    tied = sum(len(items) == peak for items in pending.values())
    gap = (len(shuffled) - tied) // (peak - 1) if peak > 1 else 1
    # When one photograph takes over half a batch, use each remaining
    # case to break its run into pieces as evenly as possible.
    dominant = None
    if gap == 1 and peak > 1:
        dominant = max(pending, key=lambda s: len(pending[s]))
        pieces = len(shuffled) - peak + 1
        breaks = {(len(shuffled) + 1) * i // pieces - 1 for i in range(1, pieces)}
    last = {}
    for index in range(len(shuffled)):
        if dominant is not None and index not in breaks:
            source = dominant
        else:
            available = (s for s in pending if s != dominant and index - last.get(s, -gap) >= gap)
            source = min(available, key=lambda s: (-len(pending[s]), last.get(s, -gap)))
        row = pending[source].pop()
        if not pending[source]:
            del pending[source]
        last[source] = index
        name = row["comparison"]
        yield row, sides[name].pop(), starts[name].pop()
