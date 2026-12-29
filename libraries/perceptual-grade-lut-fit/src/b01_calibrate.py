"""Reproduce the archived A02_1000 training denominators for B01 placement."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import a02_highlights, alt_order_run as run, f9_fit, f9_model, optimizer, xyz


def calibrate(args):
    archive = run.read(args.archive)
    design = a02_highlights.A02_1000
    code = a02_highlights.CODE
    source = xyz.load_chart(args.chart)
    if (source.size != 256 or source.digest != archive["chart"] or archive["phase"] != "final"
            or archive["entry"] != dict(code=code, design=design.fields())
            or len(archive["targets"]) != 9 or {Path(path).stem for path, _, _ in args.input} != archive["targets"].keys()):
        raise ValueError("Mismatched A02_1000 archive, grades or training chart")
    rows = {}
    starts, limit = f9_fit.BUDGET["final"]
    for path, mode, profile in args.input:
        grade = Path(path)
        row = archive["targets"][grade.stem]
        if row["mode"] != mode or grade.stem in rows:
            raise ValueError("Mismatched or repeated A02_1000 training grade")
        data = run.inputs(source, grade, mode, Path(profile))[-1]
        pair = {}
        for key in run.OBJECTIVES:
            winner = row["orders"][code][key]
            unit = np.asarray(winner["unit"])
            if (sorted(s["start"] for s in winner["starts"]) != list(range(starts))
                    or any(not 0 <= s["iterations"] <= limit for s in winner["starts"])
                    or not design.certified(design.warp_values(unit))):
                raise ValueError("Invalid A02_1000 training fit")
            scene, target, mass = data[key]
            theta = f9_model.decode(unit, design.mask(mode), design)
            coords = f9_model.render(theta, scene, mode=mode, design=design)[1]
            loss = optimizer.replay_loss(np.asarray(coords) - target, mass)
            if not np.isfinite(loss) or loss <= 0. or not np.isclose(loss, winner["loss"], rtol=1.e-8, atol=1.e-10):
                raise ValueError(f"Training replay mismatch {grade.stem} / {key}: {loss} vs {winner['loss']}")
            pair[key] = dict(unit=winner["unit"], loss=loss)
        rows[grade.stem] = dict(mode=mode, winners=pair)
    # Do not pass any holdout scores or independent validation data to the optimizer.
    return dict(code=code, chart=source.digest, targets=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    run.pin(0, 16)
    run.save(args.output_dir, calibrate(args))


if __name__ == "__main__":
    main()
