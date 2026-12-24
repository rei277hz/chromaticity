"""One design and grade per remote action. Depend on a tiny completion marker to bound concurrency."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_model as model, chart_fit, chart_weights, cli, control_convergence as solver
from . import control_toning_search as search, cpu, xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "grade", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("shard", "batch", "count"):
        parser.add_argument("--" + arg, type=int, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    starts, fit = ((model.REFINE_STARTS, model.REFINE) if args.stage == "refine"
                   else (model.STARTS, model.FULL_FIT))
    if args.selection:
        designs = [model.Design.read(d) for d in json.loads(args.selection.read_text())["next"]]
    else:
        designs = model.initial(args.stage)
    if len(designs) > args.count or (not args.selection and len(designs) != args.count):
        raise ValueError(f"Wrong {args.stage} capacity for {len(designs)} designs")
    data = None
    if args.batch < len(designs):
        d = designs[args.batch]
        if args.mode == "aces" or d.order != model.DEFAULT_ORDER or tuple(dict(d.edits)) != ("output",):
            slots = cpu.partitions(16, 16, cpus_per_worker=1)
            cli._pin(slots[args.shard % len(slots)])
            source = xyz.load_chart(args.chart)
            weights, profile = chart_weights.load_profile(args.profile, source)
            data = search.metadata(args.grade, source, profile, args.mode, [d], starts=starts, fit=fit)
            training = chart_fit.training_inputs(source, xyz.read_image(args.grade, source.size), weights, args.mode)
            jobs = search.tasks([d], args.mode, starts=starts)
            records, usage = solver.run_search(training, jobs, args.mode, fit["solver"],
                                                fit["max_iterations"], trace=False, model=model)
            data.update(records=records, cpu_usage=usage)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "search.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
