"""Matched training-only convergence trials for both protection benchmarks."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import chart_fit, chart_weights, cli, control_protection as study, control_toning_search as search
from . import cpu, full_search, xyz


DESIGNS = (study.BASELINE, study.Design("smoothstep", 60.))
REFERENCE = "reference"
LIMITS = {REFERENCE: full_search.MAX_ITERATIONS, "scaled": 1000, "gauss-newton": 400}
CHECKPOINTS = (0, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 100, 125, 150, 175,
               200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000, 1250, 1500)


class Trace:
    """Snapshot the best point a solve capped at each checkpoint would return."""

    def __init__(self, stepper):
        self.stepper = stepper
        self.rows = []
        self.started = perf_counter()

    def __call__(self, step, best, loss, gradient, evaluations, rejections, nonfinite):
        self.gradient = float(gradient)
        if step not in CHECKPOINTS:
            return
        self.rows.append(dict(
            iterations=step, jax_loss=float(loss), best_unit=best.tolist(), projected_gradient=self.gradient,
            evaluations=evaluations, backtracks=evaluations - 1 - step,
            certificate_rejections=rejections, nonfinite_trials=nonfinite,
            seconds=perf_counter() - self.started, **self.costs(),
        ))

    def costs(self):
        if self.stepper is None:
            return {"curvature_evaluations": 0, "curvature_seconds": 0., "damping_retries": 0}
        return self.stepper.costs()


def worker(training, jobs, mode, solver, limit, *, trace=True, model=study, kernels=None,
           unbounded=0, observer_factory=None, feasible=None):
    """Prime the full loss, decode and (where applicable) sampled curvature once per worker."""
    design, _, origin = jobs[0]
    if feasible is not None and not feasible(origin):
        raise ValueError("Infeasible full-fit start")
    mask = design.mask(mode)
    inputs = search._blocks(training, min(1024, len(training[0])))
    gradient = partial((kernels or search).compiled, design=design, mode=mode, model=model)
    decode = jax.jit(partial(model.decode, active=mask, design=design))
    before = perf_counter()
    jax.block_until_ready((gradient(origin, inputs), decode(origin)))
    base_seconds = perf_counter() - before
    if solver != REFERENCE:
        from . import control_curvature
        measure = kernels.per_grade_curvature if kernels else control_curvature.curvature
        make_stepper = control_curvature.prepare(solver, training, design, mode, origin, model=model,
                                                 measure_fn=measure)
    compiled = perf_counter() - before

    def run(i):
        _, start, initial = jobs[i]
        stepper = None if solver == REFERENCE else make_stepper()
        monitor = Trace(stepper) if trace else None
        begin = perf_counter()
        record = full_search.solve(
            lambda z, rows, _: gradient(z, rows), initial, inputs, None, max_iterations=limit,
            decode=decode, decode_warp=model.PARENT.warp_values,
            certify=partial(model.PARENT.certified, widths=getattr(design, "sector_widths", 60.)),
            include_unit=True, observe=monitor, stepper=stepper,
            unbounded=unbounded, feasible=feasible,
            observer=observer_factory(i) if observer_factory is not None else None,
        )
        record.update(seconds=perf_counter() - begin, design=design.key, start=start,
                      initial_unit=initial.tolist(), solver=solver, max_iterations=limit,
                      backtracks=record["evaluations"] - record["iterations"] - 1)
        if monitor is not None:
            record.update(trace=monitor.rows, projected_gradient=monitor.gradient,
                          gradient_compile_seconds=base_seconds, curvature_compile_seconds=compiled - base_seconds,
                          **monitor.costs())
        elif stepper is not None:
            record.update(stepper.costs())
        print(f"{solver} {design.key} start {start} fit {record['jax_loss']:.6g}", flush=True)
        return record

    return run, compiled


def run_search(training, jobs, mode, solver, limit, *, trace, model=study):
    if not jobs:
        return [], None
    if any(d != jobs[0][0] for d, _, _ in jobs):
        raise ValueError("Expected one design per convergence action")
    partitions = cpu.partitions(len(jobs), None, cpus_per_worker=2)
    # Interleave local and wide jobs to avoid a long tail of slower wide fits.
    jobs = sorted(jobs, key=lambda j: j[1] % (model.STARTS // 2))
    with TemporaryDirectory(prefix="convergence-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        workers, usage = cli.run_full(partial(worker, training, jobs, mode, solver, limit, trace=trace, model=model),
                                      len(jobs), partitions)
    usage["compilation_seconds"] = [w["compile_seconds"] for w in workers if w["records"]]
    return sorted((r for w in workers for r in w["records"]), key=lambda r: r["start"]), usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "grade", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--solver", choices=LIMITS, required=True)
    for arg in ("design", "shard", "shards"):
        parser.add_argument("--" + arg, type=int, required=True)
    args = parser.parse_args()
    slots = cpu.partitions(args.shards, args.shards, cpus_per_worker=1)
    cli._pin(slots[args.shard % len(slots)])
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    batch = [DESIGNS[args.design]]
    jobs = search.tasks(batch, args.mode, starts=study.STARTS)
    target = xyz.read_image(args.grade, source.size)
    training = chart_fit.training_inputs(source, target, weights, args.mode)
    limit = LIMITS[args.solver]
    records, usage = run_search(training, jobs, args.mode, args.solver, limit, trace=True)
    data = search.metadata(args.grade, source, profile, args.mode, batch, starts=study.STARTS)
    data.update(records=records, cpu_usage=usage, solver=args.solver, max_iterations=limit,
                training_rows=len(training[0]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "trials.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
