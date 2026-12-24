"""Share compiled derivatives and one thread pool across grades of the same kind."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, balance_integrated, balance_model, warp_fit, xyz


def batch(design, backend, source, inputs, workers):
    modes = {mode for _, mode, _ in inputs}
    if len(modes) != 1:
        raise ValueError("A fit batch requires one grading mode")
    mode, = modes
    # warp_fit treats each objective independently. Grade and weighting form
    # a single key so the queue can fill idle cores as individual starts stop.
    data = {}
    for grade, _, profile in inputs:
        training = run.inputs(source, grade, mode, profile)[-1]
        for objective in run.OBJECTIVES:
            data[grade.stem, objective] = training[objective]
    if len(data) != len(inputs) * len(run.OBJECTIVES):
        raise ValueError("Duplicate grade in a batch")
    outcomes = warp_fit.fit(design, data, mode, workers, 8, 250, model=backend)
    return {grade.stem: dict(grade=grade.stem, mode=mode, design=design.fields(), chart=source.digest,
                             starts=8, limit=250,
                             winners={k: outcomes[grade.stem, k] for k in run.OBJECTIVES})
            for grade, _, _ in inputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "output-dir", "previous"):
        parser.add_argument("--" + key, type=Path, required=key != "previous")
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.shard)
    fields = run.read(args.selection)["next"][args.batch]
    backend = balance_integrated if fields.get("tone_family") == "integrated" else balance_model
    design = backend.Design.read(fields)
    inputs = [(Path(grade), mode, Path(profile)) for grade, mode, profile in args.input]
    for name, result in batch(design, backend, xyz.load_chart(args.chart), inputs, workers).items():
        run.save(args.output_dir, result, name + ".json")
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
