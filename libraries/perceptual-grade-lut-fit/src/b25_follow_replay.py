"""Replay a fixed or refitted Follow layout against the matched B25 inputs."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b25_audit, b25_fit, b25_follow_fit, b25_replay, linear, xyz
from . import b25_follow_model as model


def evaluate(args):
    selection = run.read(args.selection)
    d = b25_follow_fit.design_at(selection, args.fixed)
    if d is None:
        return dict(unused=True)
    rows, inputs = [], []
    for path, mode in args.input:
        grade = Path(path)
        item = run.read(args.fits / (grade.stem + ".json"))
        if (item["design"] != d.fields() or item["code"] != d.key or item["mode"] != mode
                or tuple(item["budget"]) != b25_fit.BUDGET):
            raise ValueError("Mismatched Follow model, mode or budget")
        inputs.append(item["inputs"])
        rows.append(b25_replay.replay(d, item["fit"], mode, args.chart, grade, args.profile, item["inputs"],
                                      engine=model))
    if inputs != selection["inputs"] or len({r["grade"] for r in rows}) != 9:
        raise ValueError("Mismatched Follow grade set")
    scene = xyz.load_chart(args.chart).pixels @ linear.XYZ_D65_TO_AP1.T
    audit = b25_audit.audit(d, rows, scene, engine=model, regional_shape=False)
    return dict(inputs=inputs, code=d.key, design=d.fields(),
                label="Follow at fixed landmarks" if args.fixed else "Follow with refitted landmarks",
                grades=rows, audit=audit, budget=b25_fit.BUDGET)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "output-dir", "fits", "selection", "replay"):
        parser.add_argument("--" + name, type=Path, required=name in ("chart", "profile", "output-dir"))
    parser.add_argument("--input", action="append", nargs=2, required=True)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    run.pin(args.lane, 4)
    run.save(args.output_dir, b25_replay.validate(args, engine=model) if args.replay else evaluate(args))


if __name__ == "__main__":
    main()
