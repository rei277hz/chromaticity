"""Choose additional orders using only training losses from the two weighting schemes."""
import numpy as np

from . import alt_orders as orders


POOL = 1024
FINAL = 36
LEADERS = 5


def _measurements(values, count):
    array = np.asarray(values, dtype=float)
    if array.shape != (9, count) or not np.isfinite(array).all() or array.min() <= 0.:
        raise ValueError("Expected positive training losses for nine grades and every order")
    return array


def _ratios(keys, losses):
    values = _measurements(losses, len(keys))
    return values / values[:, [keys.index(orders.REFERENCE)]]


def _prior(photo_ratios):
    keys = sorted(photo_ratios)
    if len(keys) != orders.FINAL + 1 or not set(orders.MANDATORY) <= set(keys):
        raise ValueError("Missing previous full photo fits")
    return keys, _measurements(np.array([photo_ratios[k] for k in keys]).T, len(keys))


def _rank(keys, values):
    return [keys[i] for i in np.argsort(values, kind="stable")]


def _moves(order):
    """Relocate each operation, including either member of the adjacent X and A pairs."""
    raw = orders.expand(order)
    for token in (*raw, "DH", "SC"):
        if token not in raw:
            continue
        rest = raw.replace(token, "")
        for i in range(len(rest) + 1):
            moved = rest[:i] + token + rest[i:]
            if moved != raw:
                yield moved.replace("DH", "X").replace("SC", "A")


def _families(keys):
    return sorted(set(map(orders.family, keys)))


def pool(photo_short, photo_ratios, uniform_loss):
    """Keep prior full fits, their best neighborhoods and diverse uniform sweep leaders."""
    catalog = orders.catalog()
    prior, full = _prior(photo_ratios)
    short = photo_short["orders"]
    if (len(short) != orders.SHORT or len(set(map(orders.equivalence, short))) != len(short)
            or not set(prior) <= set(short) <= set(catalog)
            or sorted(item["order"] for item in photo_short["next"]) != sorted(set(prior) - {orders.REFERENCE})):
        raise ValueError("Mismatched photo short and full fits")
    photo = _ratios(short, photo_short["loss"])
    uniform = _ratios(catalog, uniform_loss)
    ranked = _rank(catalog, uniform.mean(axis=0))
    # Keep the earlier spelling of an equivalent hue placement to allow
    # direct reuse of the corresponding eight-start fit.
    chosen = {}

    def take(sequence, count=POOL):
        for k in sequence:
            if len(chosen) == POOL or count == 0:
                return
            key = orders.equivalence(k)
            if key not in chosen:
                chosen[key] = k
                count -= 1

    take([orders.REFERENCE, *prior])
    take(k for k in catalog if orders.family(k) == ("W", True))
    for leader in _rank(prior, full.mean(axis=0))[:LEADERS]:
        take(_moves(leader))
    take(_rank(short, photo.mean(axis=0)), 96)
    for family in _families(catalog):
        take((k for k in ranked if orders.family(k) == family), 16)
    for row in uniform:
        take(_rank(catalog, row), 12)
    for pattern in ("E", "CS", "N"):
        take((k for k in ranked if k.endswith(pattern)), 16)
    take(_rank(catalog, uniform.max(axis=0)), 64)
    take(ranked)
    if len(chosen) != POOL:
        raise ValueError("Insufficient distinct orders for paired short fits")
    return list(chosen.values())


def equivalence(order):
    """Identify equivalent full fits, leaving the earlier short-fit pool unchanged."""
    # First remove H, retaining its position relative to D, E and N. Tone
    # maps H–K brightness at fixed C/|J_A|, then Follow scales that ratio
    # by a function of brightness. Density scales the same ratio by a
    # function of hue at fixed brightness. Both preserve hue, so adjacent
    # T and D commute, including when H originally stood between them.
    raw, hue = orders.equivalence(order)
    return raw.replace("TD", "DT"), hue


def select(pool, photo_loss, uniform_loss, photo_ratios):
    """Reserve 18 new orders, then compare the leaders across both weighting schemes."""
    prior, full = _prior(photo_ratios)
    if (len(pool) != POOL or len(set(map(orders.equivalence, pool))) != POOL
            or not set(prior) <= set(pool) <= set(orders.catalog())):
        raise ValueError("Invalid paired order pool")
    photo = _ratios(pool, photo_loss)
    uniform = _ratios(pool, uniform_loss)
    both = np.vstack((photo, uniform))
    combined = _rank(pool, both.mean(axis=0))
    by_photo = _rank(pool, photo.mean(axis=0))
    by_uniform = _rank(pool, uniform.mean(axis=0))
    known = set(map(equivalence, prior))
    chosen = {equivalence(orders.REFERENCE): orders.REFERENCE}

    def take(sequence, count, *, new=False):
        for k in sequence:
            if len(chosen) == FINAL or count == 0:
                return
            key = equivalence(k)
            if key not in chosen and (not new or key not in known):
                chosen[key] = k
                count -= 1

    take(_rank(prior, full.mean(axis=0)), 4)
    take(_rank(prior, full.max(axis=0)), 2)
    take(combined, 6, new=True)
    take(by_uniform, 4, new=True)
    take(by_photo, 4, new=True)
    take(_rank(pool, both.max(axis=0)), 4, new=True)
    for family in _families(pool):
        take((k for k in combined if orders.family(k) == family), 1)
    take(by_uniform, 2)
    take(by_photo, 2)
    take(combined, FINAL)
    if len(chosen) != FINAL:
        raise ValueError("Insufficient distinct orders for paired full fits")
    return list(chosen.values())
