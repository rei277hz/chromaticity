"""Audit B06 winners after training-only selection and feasibility filtering."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_replay, b05_replay, b06_audit, b06_model as model, f9_model


def check(design, theta, *, reset=False, model=model):
    """Check decoded settings, including the physical reset of both open and display layouts."""
    valid = np.isfinite(theta).all()
    for mode in ("xyz", "aces"):
        active = design.mask(mode)
        if reset:
            valid &= np.allclose(model.decode(design.origin, active, design), theta, rtol=1.e-12, atol=1.e-10)
        if mode == "aces":
            settings = f9_model.physical(theta, design)
            ends = [f9_model.physical(model.decode(np.full_like(design.origin, u), active, design), design)
                    for u in (0., 1.)]
            # Midtones and Density have conditional bounds. Query those same
            # endpoints at the actual Shadows and Knee coordinates.
            from . import b02_model, b06_model, control_appearance as app, tone
            ends[0][10] = b02_model._mid_floor(theta[9])
            limit = b06_model.density_limit(design, theta[app.KNEE])
            for i, direction in enumerate((-1., 1.)):
                ends[i][app.SLOPE] = direction * limit
            ends[1][10] = tone.UPPER[1]
            ids = list(model.controls(design, mode) if getattr(design, "node_output", False)
                       else model.controls(design))
            valid &= np.all((ends[0][ids] <= settings[ids] + 1.e-9) & (settings[ids] <= ends[1][ids] + 1.e-9))
    return dict(passed=bool(valid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.index, model.LANES)
    row = b02_replay.replay(args, entry=model.entry, budget=model.BUDGET,
                            scores=b06_audit.scores, series=b05_replay.curves,
                            diagnostics=check, profile=b05_replay.profile_check)
    run.save(args.output_dir, row)


if __name__ == "__main__":
    main()
