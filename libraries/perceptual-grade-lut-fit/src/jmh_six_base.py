"""Reconstruct all matched edits from the nine stored Study 005 settings."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

from . import alt_order_run as run, jmh_duo_probe as probe, jmh_six_model as model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "decision", "chart", "validation", "primary-grades", "validation-grades", "profile"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    base = run.read(args.decision)
    row = base["models"][model.BASE]
    if base["format"] != "jmh-toe-005-frozen-v1" or tuple(row["layout"]) != model.design(model.BASE).layout:
        raise ValueError("Changed Study 005 settings")
    row["probe"] = probe.evaluate(args, model.BASE, row["fits"], full=True, toe=True, design=model.design)
    if abs(row["probe"]["checks"]["validation"]["min_unique"] - .04993316522675) > 1.e-8:
        raise ValueError("Cannot reproduce Study 005 independence")
    run.save(args.output_dir, base)


if __name__ == "__main__":
    main()
