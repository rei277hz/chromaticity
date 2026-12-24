"""Public arithmetic traces for every order without any chart or graded pixels."""
import argparse
from pathlib import Path

import numpy as np

from . import alt_order_knots as laws, alt_order_run as run, balance_integrated as original
from . import balance_lookup as lookup, balance_model as exact, balance_replay as replay, balance_table as tables
from . import warp_cost, warp_model


def profiles(prefix):
    costs = {}
    for d, integrated in zip(exact.ORDERS, original.ORDERS, strict=True):
        if prefix != d.prefix:
            continue
        costs[d.key] = replay.cost(d)
        target = laws.knots(d.locations)[0]
        table = tables.build(integrated.reset, target, 256, dtype=np.float32)
        for runtime in (lookup.INVERSE, lookup.PAIRED):
            if not runtime.noniterative(integrated, table):
                raise ValueError(f"Iterative inverse in {integrated.key}")
            costs[integrated.key + "-" + runtime.kind] = runtime.cost(integrated, table)
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--shard", type=int)
    inputs.add_argument("--result", type=Path, action="append")
    args = parser.parse_args()
    if args.shard is not None:
        run.pin(args.shard)
        run.save(args.output_dir, profiles(exact.PREFIXES[args.shard]))
        return
    run.pin(0)
    costs = {code: paths for path in args.result for code, paths in run.read(path).items()}
    if len(costs) != 3 * len(exact.ORDERS):
        raise ValueError("Incomplete arithmetic matrix")
    historical = replay.cost(warp_model.Design("split"), warp_model)
    data = {"weights": warp_cost.WEIGHTS, "costs": costs, "historical_split": historical}
    run.save(args.output_dir, data)


if __name__ == "__main__":
    main()
