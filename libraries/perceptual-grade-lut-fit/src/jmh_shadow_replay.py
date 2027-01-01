"""Independent 512 coverage and materialized AP1 replay of one frozen shadow finalist."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(15, 15, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane % len(lanes)])

from . import alt_order_run as run, b22_fit, jmh_probes, jmh_shadow as sh, jmh_trial, linear
from . import ok_pair, ok_report, ok_score


def replay(args):
    frozen = args.decision.read_bytes()
    digest = sha256(frozen).hexdigest()
    state = json.loads(frozen)
    if state["format"] != jmh_trial.FORMAT or state["models"][0]["id"] != "current":
        raise ValueError("Expected a frozen JMh shadow decision")
    if not 0 <= args.slot < len(state["models"]):
        return dict(unused=True, slot=args.slot, decision=digest)
    model = state["models"][args.slot]
    return replay_design(args, model, state, digest, sh.design(model["id"]))


def replay_design(args, model, state, digest, d):
    """Measure one fitted JMh variant with identical inputs on the two validation paths."""
    run.pin(0, 1)
    key = model["id"]
    rows = model["fits"]
    if (len(rows) != 9 or sorted(r["mode"] for r in rows) != ["aces"] * 7 + ["xyz"] * 2
            or tuple(model["layout"]) != d.layout):
        raise ValueError("Mismatched shadow layout or grades")
    inputs, fits, samples = {}, {}, {}
    for pair, row, training in zip(args.grades, rows, state["inputs"], strict=True):
        name, mode = row["grade"], row["mode"]
        if (name in fits or pair[0].stem != name or pair[1].stem != name
                or training["grade"] != name or training["mode"] != mode):
            raise ValueError("Mismatched validation looks")
        data = b22_fit.inputs(args.validation, pair[1], args.profile, mode, "photo", 512)
        chart, _, mass, info = data
        mse = state["mse"][name]
        inputs[name] = dict(training=training, validation=info, mse=mse)
        theta = sh.parameters(d, row["controls"])
        losses, inverse, _ = ok_score.chart_scores(d, theta, mode, mse, data, validation=True)
        row["losses"].update(losses)
        row["inverse"].append(inverse)
        row["inverse_error"] = max(row["inverse_error"], inverse["error"])
        fits[name] = row
        samples[name] = chart.pixels @ linear.XYZ_D65_TO_AP1.T, mass
    model["totals"] = ok_report._aggregate(rows)
    model["coverage"] = jmh_probes.coverage(d, rows, samples)
    measured = ok_pair.replay_models(args, inputs, {key: model}, {key: fits}, detailed=True,
                                     designs={key: d}, parameters=sh.parameters)
    return dict(id=key, inputs=inputs, decision=digest, model=model, replay=measured)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "validation", "profile", "decision"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("slot", "lane"):
        p.add_argument("--" + key, type=int, required=True)
    p.add_argument("--grades", nargs=2, action="append", type=Path, required=True)
    args = p.parse_args()
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
