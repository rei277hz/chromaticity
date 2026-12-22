"""Place constants using only the reference winners and the supported training colors."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_black, alt_dataset, alt_model as model, alt_shared, chart_fit, cli
from . import control_toning_select as trials, cpu, optimizer, xyz


PEAK, ENDPOINT, FRACTION = model.SHARED
FAMILIES = ((PEAK,), (ENDPOINT,), (FRACTION,), (ENDPOINT, FRACTION))
ORIGINAL = {PEAK: 1000., ENDPOINT: alt_black.DEFAULT, FRACTION: .5}


def seeds(family):
    keys = FAMILIES[family]
    stage = "tone" if family == 0 else "black"
    # One original and seven spread over each interval. Permute the second
    # coordinate so the joint fit starts on both sides of the diagonal.
    designs = [model.Design.make({stage: keys}, {k: ORIGINAL[k] for k in keys})]
    n = model.STARTS - 1
    for i in range(n):
        values = {}
        for j, key in enumerate(keys):
            _, low, high, _ = model.SHARED[key]
            unit = ((i if not j else (3 * i + 2) % n) + .5) / n
            values[key] = low + (high - low) * unit
        designs.append(model.Design.make({stage: keys}, values))
    return designs


def rows(args):
    source = xyz.load_chart(args.chart)
    profiles = alt_dataset.profiles(args, source)
    d = model.BASELINE
    for name, mode in args.target:
        weights, profile, _ = profiles[name]
        grade = args.grades / (name + ".exr")
        data = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        records, _ = trials.read_trials(args.trials, [[d]], grade, source, profile, mode,
                                         starts=model.STARTS, fit=model.FULL_FIT)
        _, coords = model.render(d.reset, data[0], mode=mode, design=d)
        reset = optimizer.replay_loss(np.asarray(coords) - data[1], data[2])
        _, start, loss = trials.training_winner(d, records[d], data, mode, reset, model=model)
        unit = d.origin if start is None else np.asarray(records[d][start]["best_unit"])
        yield mode, unit, data, loss


def choose(records):
    if len(records) != len(FAMILIES) * model.STARTS:
        raise ValueError("Incomplete shared placement search")
    winners = []
    for family in range(len(FAMILIES)):
        group = records[family * model.STARTS:(family + 1) * model.STARTS]
        for seed, item in zip(seeds(family), group, strict=True):
            d = model.Design.read(item["design"])
            if (item["initial"] != seed.fields() or d.ids != seed.ids
                    or not 0 <= item["iterations"] <= model.FULL_FIT["max_iterations"]
                    or len(item["grades"]) != 9 or not np.isfinite(item["grades"]).all()
                    or min(item["grades"]) < 0. or not np.isclose(item["ratio"], np.mean(item["grades"]))):
                raise ValueError("Invalid shared fit")
        winners.append(min(group, key=lambda r: (r["ratio"], max(r["grades"])))["design"])
    return {"placements": records, "next": winners}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    trials.add_common(fit)
    fit.add_argument("--display-profiles", type=Path, required=True)
    fit.add_argument("--family", type=int, required=True)
    fit.add_argument("--trials", type=Path, required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--placement", action="append", type=Path, required=True)
    collect.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        slots = cpu.partitions(len(FAMILIES), len(FAMILIES), cpus_per_worker=1)
        cli._pin(slots[args.family % len(slots)])
        training = list(rows(args))
        result = [alt_shared.fit(d, training) for d in seeds(args.family)]
    else:
        result = choose([r for path in args.placement for r in json.loads(path.read_text())])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
