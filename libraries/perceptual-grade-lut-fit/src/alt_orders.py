"""Training-only successive screening of whole and interleaved stage orders."""
import argparse
from functools import partial
from itertools import permutations
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_model as model, chart_fit, chart_weights, cli, control_curvature as curvature
from . import control_model, control_toning_select as trials, cpu, full_search, optimizer, xyz


REFERENCE = model.DEFAULT_ORDER
TOKENS = "WHDETBNSC"
ROWS = 512
SHORT = 768
STEPS = 40
FINAL = 48
# Force interpretable swaps, split Exposure at all downstream boundaries,
# compression before saturation, and reversals through both rounds.
MANDATORY = (
    REFERENCE, "TWBNA", "WBTNA", "WTNBA", "WTBAN", "BTWNA", "TBWNA", "TBNWA", "TBNAW", "ANBTW",
    "XETBNA", "XTEBNA", "XTBENA", "XTBNEA", "XTBNAE", "EXTBNA", "WTBNCS", "WSTBNC", "WCTBNS",
    "HTDBNEA", "HTSBNDCE", "CNSBTEX",
)


def catalog():
    # Enumerate the native joint Warp separately. Its Exposure uses input hue
    # and saturation even though its scale is applied after changing density.
    # Adjacent D then H can share one lookup (X). Adjacent S then C is A.
    return ["".join(p).replace("DH", "X").replace("SC", "A")
            for family in ("WTBNSC", "HDETBNSC") for p in permutations(family)]


def expand(order):
    return order.replace("X", "DH").replace("A", "SC")


def equivalence(order):
    # A pure hue rotation commutes with the four rotationally symmetric
    # operations. Keep its position relative to Density, Exposure and Toning.
    raw = expand(order)
    if "H" not in raw:
        return raw, None
    return raw.replace("H", ""), sum(c in "DEN" for c in raw[:raw.index("H")])


def family(order):
    return ("W" if "W" in order else "X" if "X" in order else "H", "A" in order)


def shortlist(orders, scores, count):
    """Keep best ratios, grade specialists and every topology, breaking ties deterministically."""
    scores = np.asarray(scores)
    if (len(set(orders)) != len(orders) or scores.shape != (9, len(orders)) or not np.isfinite(scores).all()
            or scores.min() <= 0. or not set(MANDATORY) <= set(orders)):
        raise ValueError("Invalid stage order measurements")
    ratios = scores / scores[:, orders.index(REFERENCE), None]
    mean = ratios.mean(axis=0)
    ranking = [orders[i] for i in np.argsort(mean, kind="stable")]
    keep = list(MANDATORY)
    seen = set(map(equivalence, keep))

    def take(sequence, n):
        for order in sequence:
            if len(keep) == count or n == 0:
                return
            if equivalence(order) not in seen:
                keep.append(order)
                seen.add(equivalence(order))
                n -= 1

    if count == SHORT:
        take((s for s in ranking if family(s) == ("W", True)), 120)
    for group in sorted(set(map(family, orders))):
        take((s for s in ranking if family(s) == group), 40 if count == SHORT else 1)
    for per_grade in ratios:
        take((orders[i] for i in np.argsort(per_grade, kind="stable")), 12 if count == SHORT else 1)
    take(ranking, count)
    if len(keep) != count:
        raise ValueError("Insufficient distinct orders")
    return keep


def indices(order):
    codes = [TOKENS.index(k) for k in expand(order)]
    return np.asarray(codes + [len(TOKENS)] * (8 - len(codes)), dtype=np.int32)


def dynamic(theta, scene, codes, mode):
    """A single executable for every order, including gradients through the chosen path."""
    def branch(token):
        return lambda rows: model.advance(token, theta, rows, model.BASELINE)

    functions = tuple(map(branch, TOKENS)) + (lambda rows: rows,)

    def step(points, code):
        return jax.lax.switch(code, functions, points), None

    points, _ = jax.lax.scan(jax.checkpoint(step), control_model.enter(theta, scene), codes)
    return model.output(theta, points, mode, model.BASELINE)[1]


def loss(theta, data, codes, mode):
    scene, target, mass = data
    return jnp.average(jnp.sum((dynamic(theta, scene, codes, mode) - target)**2, axis=1), weights=mass)


@partial(jax.jit, static_argnames=("mode",))
def sweep(theta, data, codes, mode):
    return jax.lax.map(lambda row: loss(theta, data, row, mode), codes)


def fit(orders, training, sampled, winner, mode, *, steps=STEPS):
    """Two matched starts. Share initial reference scales across orders, rescore on full training."""
    ref = model.BASELINE
    decode = jax.jit(partial(model.decode, design=ref, active=ref.mask(mode)))
    gradient = jax.jit(jax.value_and_grad(lambda z, code: loss(decode(z), sampled, code, mode)))
    evaluate = jax.jit(lambda theta, code: loss(theta, training, code, mode))
    starts = (winner, ref.origin)
    diagonals = [np.asarray(curvature.curvature(z, sampled[0], sampled[2], design=ref, mode=mode,
                                               diagonal=True, model=model)) for z in starts]
    values = []
    for order in orders:
        code = indices(order)
        scores = []
        for z, diagonal in zip(starts, diagonals, strict=True):
            stepper = curvature.Stepper("scaled", lambda _: diagonal)
            result = full_search.solve(lambda x, *_: gradient(x, code), z, None, None, max_iterations=steps,
                                       decode=decode, decode_warp=model.PARENT.warp_values,
                                       certify=model.PARENT.certified, stepper=stepper)
            scores.append(float(evaluate(np.array(result["settings"]), code)))
        values.append(scores)
    return values


def measure(args):
    slots = cpu.partitions(16, 16, cpus_per_worker=1)
    cli._pin(slots[args.shard % len(slots)])
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    mode = args.mode
    training = chart_fit.training_inputs(source, xyz.read_image(args.grade, source.size), weights, mode)
    ref = model.BASELINE
    records, _ = trials.read_trials(args.trials, [[ref]], args.grade, source, profile, mode,
                                    starts=model.STARTS, fit=model.FULL_FIT)
    _, coords = model.render(ref.reset, training[0], mode=mode, design=ref)
    reset = optimizer.replay_loss(np.asarray(coords) - training[1], training[2])
    theta, start, _ = trials.training_winner(ref, records[ref], training, mode, reset, model=model)
    ids, mass = curvature.sample(training[2], ROWS)
    sampled = (training[0][ids], training[1][ids], mass)
    if args.selection:
        orders = json.loads(args.selection.read_text())["orders"]
        unit = np.asarray(records[ref][start]["best_unit"]) if start is not None else ref.origin
        scores = fit(orders, training, sampled, unit, mode)
    else:
        orders = catalog()
        codes = np.stack(list(map(indices, orders)))
        scores = np.asarray(sweep(theta, sampled, codes, mode)).tolist()
    return {"grade": args.grade.stem, "mode": mode, "orders": orders, "loss": scores, "start": start}


def collect(rows, first):
    orders = first["orders"] if first else catalog()
    if (len(rows) != 9 or len({r["grade"] for r in rows}) != 9
            or any(r["orders"] != orders for r in rows)):
        raise ValueError("Mismatched stage order batches")
    scores = np.asarray([r["loss"] for r in rows])
    if first:
        if scores.shape != (9, SHORT, 2) or not np.isfinite(scores).all():
            raise ValueError("Incomplete short fits")
        scores = scores.min(axis=2)
    selected = shortlist(orders, scores, FINAL + 1 if first else SHORT)
    if not first:
        return {"orders": selected}
    return {"orders": orders, "grades": [r["grade"] for r in rows], "loss": scores.tolist(),
            "screened": len(catalog()), "sample_rows": ROWS, "short_iterations": STEPS,
            "next": [model.Design(order=s).fields() for s in selected if s != REFERENCE]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--result", action="append", type=Path)
    parser.add_argument("--mode", choices=chart_fit.MODES)
    parser.add_argument("--shard", type=int)
    for arg in ("chart", "grade", "profile", "trials"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    if args.result:
        first = json.loads(args.selection.read_text()) if args.selection else None
        data = collect([json.loads(p.read_text()) for p in args.result], first)
    else:
        data = measure(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
