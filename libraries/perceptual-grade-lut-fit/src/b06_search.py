"""Select B06 families and freeze finalists without using any test pixels."""
import argparse
from itertools import product
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b05_model, b05_replay
from . import b06_model as model, b06_screen as screen, control_landmarks, tone


def validated(rows, expected):
    if len(rows) != len(expected) or {tuple(r["spec"]) for r in rows} != set(expected):
        raise ValueError("Missing or duplicate B06 design")
    for row in rows:
        d = model.Design.read(row["design"])
        if (d.key != row["code"] or tuple(row["spec"]) != (d.tone_id, d.regional_id, d.appearance_id)
                or row["boundaries"] != screen.boundaries(d, expanded=True)
                or not 0 < row["ratio"] < np.inf or row["sample"]["iterations"] > 30
                or len(row["ratios"]) != 18 or not np.isclose(row["ratio"], np.mean(row["ratios"]))):
            raise ValueError("Invalid B06 screen")
        row["count"] = len(model.controls(d))
        row["curvature"] = b05_replay.standardized(d)["max_curvature"]
    return sorted(rows, key=lambda row: (row["ratio"], row["code"]))


def tradeoff(row):
    # A provisional training preference only. Count widened limits too.
    # One pressure event costs 0.5 points, one extra slider costs one point.
    # Standardize the displacement to isolate spacing from saturation strength.
    return (row["ratio"] + .005 * row["limits"]["pressure"] + .01 * (row["count"] - 13)
            + .01 * np.log2(1. + row["curvature"] / 20.), row["code"])


def crossing(rows):
    rows = validated(rows, screen.SINGLES)
    groups = []
    for i in range(3):
        choices = [r for r in rows if r["spec"][i] != "base"]
        # One accuracy and one ergonomic pick from each group. Avoid
        # spending both slots on the same law with a different limit.
        first = choices[0]["spec"][i]
        def family(name):
            for prefix in ("sc", "odds", "h" if i == 1 else "swap-"):
                if name.startswith(prefix):
                    return prefix
            return name
        pool = [r for r in choices if family(r["spec"][i]) != family(first)]
        second = min(pool, key=tradeoff)["spec"][i]
        groups.append(["base", first, second])
    return groups, [spec for spec in product(*groups) if spec not in screen.SINGLES]


def shortlist(singles, crossed):
    groups, pending = crossing(singles)
    rows = validated(singles + crossed, screen.SINGLES + pending)
    by_spec = {tuple(r["spec"]): r for r in rows}
    grid = [by_spec[spec] for spec in product(*groups)]
    within = [r for r in rows if r["ratio"] <= 1.05 * rows[0]["ratio"]]
    selected = {}
    def add(row):
        selected[row["code"]] = row
    add(by_spec[screen.BASE])
    add(rows[0])
    add(min(within, key=lambda r: (r["limits"]["pressure"], tradeoff(r))))
    add(min(within, key=lambda r: (r["count"], tradeoff(r))))
    for i in range(3):
        add(min((r for r in grid if r["spec"][i] != "base"), key=tradeoff))
    for row in sorted(grid, key=tradeoff):
        if len(selected) >= model.LANES:
            break
        add(row)
    return dict(groups=groups, screen=[{k: v for k, v in r.items() if k != "units"} for r in rows],
                selected=list(selected.values()))


def selection(finalists, placements):
    lookup = {r["code"]: r for r in finalists["selected"]}
    if len(placements) != model.LANES or {r["code"] for r in placements} != lookup.keys():
        raise ValueError("Incorrect B06 shortlist")
    for p in placements:
        d = model.Design.read(p["design"])
        if (d.key != p["code"] or p["chart"] != finalists["chart"] or p["iterations"] > 40
                or not 0. < p["ratio"] < np.inf or p["boundaries"] != screen.boundaries(d, expanded=True)):
            raise ValueError("Incorrect B06 continuous placement")
    return dict(chart=finalists["chart"], screen=finalists["screen"], groups=finalists["groups"],
                placements=placements, next=[dict(code=p["code"], design=p["design"]) for p in placements])


def starts_for(batch, mode, *, starts):
    if starts not in (2, 4):
        raise ValueError("Expected two or four matched starts")
    design, = batch
    locations = list(design.locations)
    locations[7] = min(locations[7], control_landmarks.neutral(tone.UPPER[2]))
    prior = b05_model.Design(12, locations=tuple(locations), saturation=design.saturation)
    jobs = []
    draws = b02_search.starts_for([prior], mode, starts=8)
    for i, source in enumerate((0, 1) if starts == 2 else (0, 1, 4, 5)):
        _, _, unit = draws[source]
        z = design.transport(unit, mode)
        if unit[11] == prior.origin[11]:
            z[11] = design.origin[11]
        jobs.append((design, i, z))
    return jobs


def read_batch(folder, count):
    jobs = [run.read(folder / f"{i}.json") for i in range(count)]
    chart, = {job["chart"] for job in jobs}
    return chart, [row for job in jobs for row in job["results"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "selection", "singles", "cross", "placements", "finalists", "trials"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.singles:
        chart, rows = read_batch(args.singles, len(screen.GROUPS))
        if args.cross:
            digest, crossed = read_batch(args.cross, 20)
            if chart != digest:
                raise ValueError("Mismatched B06 charts")
            result = shortlist(rows, crossed)
        else:
            groups, pending = crossing(rows)
            result = dict(groups=groups, pending=pending)
        run.save(args.output_dir, dict(chart=chart, **result))
    elif args.placements:
        records = [run.read(args.placements / f"{i}.json") for i in range(model.LANES)]
        run.save(args.output_dir, selection(run.read(args.finalists), records))
    elif args.trials:
        b03_feasibility.screen_trials(args, model, model.LANES)
    else:
        b02_search.refit(args, entry=model.entry, lanes=model.LANES, budget=model.BUDGET, make_jobs=starts_for)


if __name__ == "__main__":
    main()
