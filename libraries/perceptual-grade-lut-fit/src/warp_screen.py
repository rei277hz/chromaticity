"""Two-start Warp screen. Each job shares one gradient for the whole 192-law family."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, control_curvature as curvature, control_toning_search as search
from . import full_search, warp_model as model, xyz


def fit(design, mode, data, workers, *, steps=40, indices=None):
    active = design.mask(mode)
    decode = jax.jit(partial(model.decode, active=active, design=design))

    def loss(unit, choice, rows):
        scene, target, mass = rows
        result = model.predict(decode(unit), scene, mode=mode, design=design, choice=choice)[1]
        return jnp.average(jnp.sum((result - target)**2, axis=1), weights=mass)

    gradient = jax.jit(jax.value_and_grad(loss))
    evaluate = jax.jit(loss)
    samples = {k: run.sample(rows) for k, rows in data.items()}
    origins = {}
    for scale in (1, 2):
        parent = model.Design(design.family, model.kernels.CHOICES.index((0, scale, 0)))
        draws = search.tasks([parent], mode, starts=8)
        origins[scale] = (parent.origin, draws[4][2])

    # Use a common curvature estimate at each start. Only the physical range
    # changes the scale of the EV coordinates. No refresh is due before step 50.
    diagonals = {}
    for k, rows in samples.items():
        for scale, starts in origins.items():
            d = model.Design(design.family, model.kernels.CHOICES.index((0, scale, 0)))
            for i, z in enumerate(starts):
                diagonals[k, scale, i] = np.asarray(curvature.curvature(
                    z, rows[0], rows[2], design=d, mode=mode, diagonal=True, model=model))

    def solve(index, k, i):
        choice = model.kernels.CHOICES[index]
        scale = choice[1]
        start = origins[scale][i]
        diagonal = diagonals[k, scale, i]
        code = jnp.array(choice, dtype=jnp.int32)
        result = full_search.solve(
            lambda z, *_: gradient(z, code, samples[k]), start, None, None, max_iterations=steps,
            decode=decode, decode_warp=model.PARENT.warp_values, certify=model.PARENT.certified,
            include_unit=True, stepper=curvature.Stepper("scaled", lambda _: diagonal))
        return float(evaluate(np.asarray(result["best_unit"]), code, data[k]))

    if indices is None:
        indices = range(len(model.kernels.CHOICES))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = {(index, k, i): pool.submit(solve, index, k, i)
                 for index in indices for k in samples for i in range(2)}
        return {model.Design(design.family, index).key:
                {k: [queue[index, k, i].result() for i in range(2)] for k in samples} for index in indices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--family", choices=model.FAMILIES, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.shard, 45)
    source = xyz.load_chart(args.chart)
    data = run.inputs(source, args.grade, args.mode, args.profile)[-1]
    scores = fit(model.Design(args.family), args.mode, data, workers)
    run.save(args.output_dir, dict(grade=args.grade.stem, family=args.family, mode=args.mode,
                                   chart=source.digest, scores=scores))


if __name__ == "__main__":
    main()
