"""Audit both archived B05 starts and their frozen winners on the B06 charts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b05_model, b06_audit, b06_model, f9_replay, linear, xyz


def audit(archive, source, grades):
    if archive["chart"] != source.digest or tuple(archive["budget"]) != b06_model.BUDGET:
        raise ValueError("Unmatched archived B05 chart or budget")
    best = archive["best"]
    prior = b05_model.Design.read(archive["models"][best]["effective_design"])
    if prior.geometry != 0 or prior.response != 2 or prior.gaps != (.05,) * 4:
        raise ValueError("B06 expects the B05 G0 U5 winner with a closed neutral band")
    design = b06_model.Design(locations=prior.locations, saturation=prior.saturation)
    backend = b06_model.backend(design)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    results = {}
    for grade, (mode, target, keep, weights) in grades.items():
        row = archive["targets"][grade]
        if row["mode"] != mode:
            raise ValueError("Archived grade mode changed")
        pairs = results[grade] = {}
        for w in run.OBJECTIVES:
            fit = row["orders"][best][w]
            result = b06_audit.audit(design, backend, mode, fit, scene, target, keep,
                                     weights[w][keep], ~source.holdout[keep])
            if not np.isclose(result["base"]["holdout"], fit["holdout"][w]["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError("Archived B05 settings no longer reproduce holdout")
            pairs[w] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    run.pin(0, b06_model.LANES)
    source = xyz.load_chart(args.chart)
    results = audit(run.read(args.archive), source, f9_replay._grades(args, source))
    run.save(args.output_dir, dict(chart=source.digest, grade_audits=results))


if __name__ == "__main__":
    main()
