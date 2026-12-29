"""Refit the references using two local draws and two moderated wider draws."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b03_model, b03_search, b06_search, b08_model
from .a02_highlights import A02_1000


S3 = "B08-legacy-AV-QQ-b4-r0-03"
PEAK = "B08-peak-CF-QO-b4-r2.5-00"
FACTORS = (1., 1., .25, .5)


def starts_for(batch, mode, *, starts, factors=FACTORS):
    """Moderate the same physical draws before transporting to any wider box."""
    d, = batch
    base = d.prior if hasattr(d, "prior") else d
    # A02 has its own physical controls. B03 draws the same Sobol rows
    # (0, 1, 4, 5) in those coordinates before the common moderation.
    sampler = b03_search if base == A02_1000 else b06_search
    draws = sampler.starts_for([base], mode, starts=starts)
    jobs = []
    for _, i, unit in draws:
        if i >= 2:
            unit = base.origin + factors[i] * (unit - base.origin)
        if hasattr(d, "from_s3"):
            unit = d.from_s3(unit, mode, base)
        if not (np.all((0. <= unit) & (unit <= 1.)) and d.certified(d.warp_values(unit))):
            raise ValueError(f"Uncertified B09 draw {i}")
        jobs.append((d, i, unit))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "trials", "archive"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--starts", type=int)
    parser.add_argument("--a02", action="store_true")
    args = parser.parse_args()
    if args.archive:
        archive = run.read(args.archive)
        refs = [dict(code=k, design=archive["models"][k]["effective_design"]) for k in (S3, PEAK)]
        if archive["reference"] != S3 or tuple(archive["budget"]) != b08_model.budget(4):
            raise ValueError("Expected matched B08 confirmation")
        run.save(args.output_dir, dict(chart=archive["chart"], next=refs))
    elif args.a02:
        b02_search.refit(args, entry=b03_model.entry, lanes=1, budget=b08_model.budget(4),
                         make_jobs=starts_for)
    elif args.trials:
        b03_feasibility.screen_trials(args, b08_model, args.lanes, budget=b08_model.budget(args.starts))
    else:
        b02_search.refit(args, entry=b08_model.entry, lanes=args.lanes, budget=b08_model.budget(args.starts),
                         make_jobs=starts_for)


if __name__ == "__main__":
    main()
