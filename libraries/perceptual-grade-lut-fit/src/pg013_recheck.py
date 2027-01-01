"""Step down from a failed fresh Toning Shadows fit using only 256 chart results."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, pg012_chart_select as selection


def lower(sweep):
    check = sweep.get("recheck")
    if check is None or not check["decision"]["reasons"]:
        return []
    rows = sweep["sweep"]["rows"]
    indices = range(sweep["sweep"]["recommended"] - 1, 0, -1)
    return [dict(positions=rows[i]["positions"], ev=rows[i]["ev"]) for i in indices]


def choose(sweep, rows):
    expected = lower(sweep)
    if ([r["positions"] for r in rows] != [r["positions"] for r in expected]
            or any(r["ev"] != e["ev"] for r, e in zip(rows, expected, strict=True))):
        raise ValueError("The rechecks must cover every intervening half stop in descending order")
    winner = next((r for r in rows if not r["decision"]["reasons"]), sweep["final"])
    return dict(sweep, lower=rows, final=winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--row", type=Path, action="append")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--slots", type=int)
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--origin", action="store_true")
    args = parser.parse_args()
    run.pin(0, 4)
    sweep = run.read(args.sweep)
    if args.origin:
        result = dict(space=sweep["space"], final=sweep["models"].get(sweep["selected"]))
    elif args.baseline:
        baseline = {p.stem: run.read(p) for p in args.baseline.glob("*.json")}
        trials = [dict(r, decision=selection.judge(r, baseline))
                  for r in map(run.read, args.row) if not r.get("unused")]
        result = choose(sweep, trials)
    else:
        grid = lower(sweep)
        if len(grid) > args.slots:
            raise ValueError("Increase the number of Toning Shadows confirmation slots")
        result = dict(space=sweep["space"], inputs=sweep["sweep"]["inputs"] if grid else [], next=grid)
    run.save(args.output_dir, result)
