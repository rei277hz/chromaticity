"""Interleave pairs of passes around training leaders, keeping the original sliders."""
from itertools import combinations, zip_longest

import numpy as np

from . import alt_order_pool as prior, alt_orders as orders


POOL = 512
FINAL = 12
SPLITS = {"ee": "E", "dd": "D", "nn": "N", "cc": "C", "ss": "S", "PR": "D", "LU": "N"}

# Hue commutes with radial stages. Density adjusts C/|J_A| at fixed H–K,
# so it commutes with H–K Tone and its ratio-based Follow. Exclude moving
# upper Toning across Black alone as a diversity heuristic for the current
# anchors. With lower Toning anchors this last swap can have a visible effect.
_COMMUTE = {"H": "TBCcSs", "T": "DdPR", "B": "U"}


def _commute(a, b):
    return b in _COMMUTE.get(a, "") or a in _COMMUTE.get(b, "")


def _key(order):
    # Each operation is identified by its noncommuting predecessors. This
    # also distinguishes alternating and nested occurrences of two half steps.
    return tuple(sorted((token, "".join(sorted(c for c in order[:i] if not _commute(token, c))))
                        for i, token in enumerate(order)))


def _splits(order):
    return tuple(pair for pair in SPLITS if pair[0] in order)


def _separated(order, pair):
    left, right = pair
    i, j = (k for k, c in enumerate(order) if c in pair)
    return any(not _commute(left, c) and not _commute(c, right) for c in order[i + 1:j])


def _valid(order):
    pairs = _splits(order)
    if not 1 <= len(pairs) <= 2:
        return False
    expected = "HDETBNSC"
    for pair in pairs:
        expected = expected.replace(SPLITS[pair], pair)
    return sorted(expected) == sorted(order) and all(_separated(order, p) for p in pairs)


def _variants(order, pairs):
    """Keep one part at the original site and put the other at a different boundary."""
    if not pairs:
        yield order
        return
    pair, *remaining = pairs
    for anchor, moved in dict.fromkeys((pair, pair[::-1])):
        base = order.replace(SPLITS[pair], anchor)
        for i in range(len(base) + 1):
            result = base[:i] + moved + base[i:]
            if _separated(result, pair):
                yield from _variants(result, remaining)


def _leaders(photo_ratios, uniform_loss):
    keys, full = prior._prior(photo_ratios)
    catalog = orders.catalog()
    uniform = prior._ratios(catalog, uniform_loss)
    photo_rank = prior._rank(keys, full.mean(axis=0))
    uniform_rank = prior._rank(catalog, uniform.mean(axis=0))
    seen = set()

    def distinct(ranking):
        for order in ranking:
            if "W" in order:
                continue
            expanded = orders.expand(order)
            key = _key(expanded)
            if key not in seen:
                seen.add(key)
                yield expanded

    # The uniform ranking is also the reserve if several leaders differ
    # solely in the placement of the pass being split.
    for row in zip_longest(distinct(photo_rank), distinct(uniform_rank)):
        yield from (s for s in row if s is not None)


def pool(photo_ratios, uniform_loss):
    """Sample 46 orders per single split and 10 per compatible pair of splits."""
    leaders = _leaders(photo_ratios, uniform_loss)
    seeds = [next(leaders) for _ in range(12)]
    result = {}
    rng = np.random.default_rng(20261222)

    def add(pairs, count):
        def choices(seed):
            # Vary the depth and direction of the relocation independently
            # of lexical token order. Sort before shuffling for reproducibility.
            variants = sorted(set(_variants(seed, pairs)))
            rng.shuffle(variants)
            return variants

        def placements():
            for row in zip_longest(*(choices(s) for s in seeds)):
                yield from (k for k in row if k is not None)
            for seed in leaders:
                seeds.append(seed)
                yield from choices(seed)

        for order in placements():
            key = _key(order)
            if key not in result:
                result[key] = order
                count -= 1
                if count == 0:
                    return
        raise ValueError("Insufficient distinct placements for split passes")

    for pair in SPLITS:
        add([pair], 46)
    for a, b in combinations(SPLITS, 2):
        if SPLITS[a] != SPLITS[b]:
            add([a, b], 10)
    return list(result.values())


def _ratios(loss, reference):
    ref = np.asarray(reference, dtype=float)
    if ref.shape != (9,) or not np.isfinite(ref).all() or ref.min() <= 0.:
        raise ValueError("Expected a positive short-fit reference loss per grade")
    return prior._measurements(loss, POOL) / ref[:, None]


def select(pool, photo_loss, uniform_loss, photo_ref, uniform_ref):
    """Choose twelve training leaders, covering all splits and at least two double splits."""
    if len(pool) != POOL or len(set(map(_key, pool))) != POOL or not all(map(_valid, pool)):
        raise ValueError("Invalid creative order pool")
    photo = _ratios(photo_loss, photo_ref)
    uniform = _ratios(uniform_loss, uniform_ref)
    joint = np.vstack((photo, uniform))
    ranked = prior._rank(pool, joint.mean(axis=0))
    chosen = []

    def take(sequence):
        chosen.append(next(k for k in sequence if k not in chosen))

    take(ranked)
    take(prior._rank(pool, photo.mean(axis=0)))
    take(prior._rank(pool, uniform.mean(axis=0)))
    take(prior._rank(pool, joint.max(axis=0)))
    while sum(len(_splits(k)) == 2 for k in chosen) < 2:
        take(k for k in ranked if len(_splits(k)) == 2)
    for pair in SPLITS:
        if all(pair not in _splits(k) for k in chosen):
            take(k for k in ranked if pair in _splits(k))
    while len(chosen) < FINAL:
        take(ranked)
    return chosen
