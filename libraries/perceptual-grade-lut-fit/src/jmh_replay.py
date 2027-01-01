"""Independent 512 and stored-AP1 replay after final JMh layout selection."""
import argparse
from functools import partial
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_run as run, b22_fit, jmh_decide, jmh_grid, jmh_train
from . import ok_model, ok_pair, ok_place, ok_report, ok_score, ok_study, ok_train


@partial(jax.jit, static_argnames=("mode", "d"))
def _loss(theta, v, scene, target, weights, mse, *, mode, d):
    adjusted = theta.at[alt_black.LEVEL].multiply(d.layout[7] / v[7])
    prediction = ok_train.predict(adjusted, scene, mode, d, v)
    residual = ok_train.normalized(ok_train.features(prediction), mse) - target
    return jnp.average(jnp.sum(residual**2, axis=1), weights=weights)


def sensitivity(args, model, inputs, expansion):
    """Keep absolute source nits and Black lift fixed while varying each rounded landmark."""
    d = ok_model.design("jmh", model["layout"])
    lift = max(r["controls"]["merged_black_level"] for r in model["fits"])
    minimum = lift * d.layout[7] / d.limits["merged_black_level"][1]
    moves = list(jmh_grid.one_tick(d.layout, expansion, minimum_black=minimum))
    change_rows = []
    baseline = []
    for (primary, _), row in zip(args.grades, model["fits"], strict=True):
        grade, mode = row["grade"], row["mode"]
        data, mse, info = ok_train.training(args.chart, primary, args.profile, mode)
        if info != inputs[grade]["training"]:
            raise ValueError("Changed sensitivity data")
        theta = ok_model.parameters(d, row["controls"])

        def score(v):
            return float(_loss(theta, jnp.asarray(v), *data, jnp.asarray(mse), mode=mode, d=d))

        reference = score(d.layout)
        if not np.isclose(reference, row["losses"]["train"]["mix"], rtol=1.e-6, atol=1.e-9):
            raise ValueError(f"Unmatched frozen sensitivity probe for {grade}")
        baseline.append(reference)
        change_rows.append([score(v) for _, _, v in moves])
    weights = [.25 if r["mode"] == "xyz" else 1. / 14. for r in model["fits"]]
    balanced = np.average(change_rows, axis=0, weights=weights) / np.average(baseline, weights=weights)
    changes = 100. * (np.asarray(change_rows) / np.asarray(baseline)[:, None] - 1.)
    result = []
    for k, (i, sign, v) in enumerate(moves):
        name = ok_place.NAMES[i]
        nits = ok_study.landmarks(ok_model.design("jmh", v))[name]["nits"]
        result.append(dict(index=i, name=name, direction=sign, value=v[i], nits=nits,
                           change=float(100. * (balanced[k] - 1.)),
                           grades={r["grade"]: float(changes[j, k]) for j, r in enumerate(model["fits"])}))
    return result


def frozen(path):
    report = run.read(path)
    if report["format"] != jmh_train.FORMAT or any(
            report[k] != v for k, v in jmh_decide.decide(report["models"]).items()):
        raise ValueError("Changed frozen holdout decision")
    return report, sha256(path.read_bytes()).hexdigest()


def replay(args):
    run.pin(args.lane, 15)
    state, digest = frozen(args.decision)
    key = args.id
    models = {m["id"]: m for m in state["models"]}
    if key not in models:
        return dict(unused=True, id=key, decision=digest)
    model = models[key]
    d = ok_model.design(model["space"], model["layout"])
    inputs = {}
    fits = {}
    for pair, row, training in zip(args.grades, model["fits"], state["inputs"], strict=True):
        name, mode = row["grade"], row["mode"]
        if pair[0].stem != name or pair[1].stem != name or training["grade"] != name:
            raise ValueError("Mismatched validation looks")
        data = b22_fit.inputs(args.validation, pair[1], args.profile, mode, "photo", 512)
        mse = state["mse"][name]
        inputs[name] = dict(training=training, validation=data[-1], mse=mse)
        theta = ok_model.parameters(d, row["controls"])
        losses, inverse, _ = ok_score.chart_scores(d, theta, mode, mse, data, validation=True)
        row["losses"].update(losses)
        row["inverse"].append(inverse)
        row["inverse_error"] = max(row["inverse_error"], inverse["error"])
        fits[name] = row
    model["totals"] = ok_report._aggregate(model["fits"])
    probes = []
    if key == state["selected"]:
        probes = sensitivity(args, model, inputs, state["placements"]["fixed"]["expansion"])
    measured = ok_pair.replay_models(args, inputs, {key: model}, {key: fits}, detailed=True)
    return dict(id=key, inputs=inputs, decision=digest, model=model, sensitivity=probes, replay=measured)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "validation", "profile", "decision"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--grades", nargs=2, action="append", type=Path, required=True)
    args = p.parse_args()
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
