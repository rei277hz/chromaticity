"""Replay matched starts and check the fitted stages in small, independently cacheable batches."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_dataset, alt_diagnostics, alt_model as model, alt_select, alt_warp
from . import cli, control_scores as scores, control_toning_replay as replay, control_toning_select as trials, cpu, xyz


def measure(theta, design, scene, mode, residual, weights, halves, *, keep):
    if keep is not None:
        scene, residual, weights = scene[keep], residual[keep], weights[keep]
        halves = {k: v[keep] for k, v in halves.items()}
    return alt_diagnostics.measure(theta, design, scene, mode, residual, weights, halves)


def physical_settings(entry, d):
    # The Warp certificate operates on the original unit box. Convert the
    # extended exposure ranges back to physical EV for the user-facing export.
    winner = entry["winner"]
    options = dict(d.edits).get("warp", ())
    theta = [winner["settings"][name] for name in d.names()]
    winner["settings"] = dict(zip(d.names(), alt_warp.physical(options, theta).tolist(), strict=True))
    winner["curves"].pop("neutral_output_ucs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    trials.add_common(parser)
    parser.add_argument("--phase", choices=(*alt_select.PHASES, "refine"), required=True)
    parser.add_argument("--display-profiles", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    slots = cpu.partitions(16, 16, cpus_per_worker=1)
    cli._pin(slots[args.shard % len(slots)])
    selection = json.loads(args.selection.read_text()) if args.selection else None
    designs = alt_select.designs(args.phase, selection)[args.offset:args.offset + args.count]
    source = xyz.load_chart(args.chart)
    profiles = alt_dataset.profiles(args, source)
    groups = scores.source_groups(source)
    result = {"phase": args.phase, "chart_sha256": source.digest, "targets": {},
              "designs": {d.key: d.fields() for d in designs}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, mode in args.target:
        batches = alt_select.batches(designs, mode)
        if not any(batches):
            continue
        weights, profile, mask = profiles[name]
        grade = args.grades / (name + ".exr")
        keep = alt_dataset.rec709_mask(xyz.read_image(grade, source.size)) if mask else None
        target = replay.target(args.trials, args.output_dir, args.phase, batches, grade,
                               mode, source, profile, weights, groups, model=model, offset=args.offset,
                               measure=partial(measure, keep=keep), individual_reset=True,
                               budget=(model.REFINE_STARTS, model.REFINE) if args.phase == "refine" else None)
        target.pop("holdout_ramp_ucs")
        target.update(weights=profile, coverage=scores.coverage(source, weights, groups))
        if mask:
            target["filter"] = mask
            np.save(args.output_dir / name / "included.npy", keep.reshape(source.size, source.size), allow_pickle=False)
        for d in designs:
            if alt_select.applies(d, mode):
                physical_settings(target["designs"][d.key], d)
        result["targets"][name] = target
    (args.output_dir / "metrics.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
