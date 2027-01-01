"""Independent chart checks after the settings are frozen. No fitting in this step."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(8, 8, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane])

import numpy as np

from . import alt_order_run as run, b22_fit, jmh_duo_probe as probe, jmh_shadow as sh
from . import jmh_six_model as model, ok_pair, ok_report, ok_score


def evaluate(args):
    k = args.key
    d = model.design(k)
    base = run.read(args.base)["models"][model.BASE]
    fixed = k in (model.BASE, model.CONTINUOUS)
    row = (dict(base, id=k, name=d.name) if fixed else run.read(args.fits)["models"][k])
    if k != model.BASE:
        row["probe"] = probe.evaluate(args, k, row["fits"], full=True, toe=True, design=model.design)
    ref = sh.frozen()["inputs"]
    args.grades = [(args.primary_grades / (n + ".exr"), args.validation_grades / (n + ".exr")) for n in ref]
    fits = {r["grade"]: r for r in row["fits"]}
    if len(row["fits"]) != 9 or fits.keys() != ref.keys() or tuple(row["layout"]) != d.layout:
        raise ValueError("Mismatched fits in chart replay")
    for name, r in fits.items():
        theta = sh.parameters(d, r["controls"])
        mode = r["mode"]
        # The two arithmetic repairs leave every measured training target unchanged.
        # Verify this explicitly before transferring the historical fit.
        if fixed:
            primary = b22_fit.inputs(args.chart, args.primary_grades / (name + ".exr"), args.profile, mode, "photo", 256)
            primary_losses, _, _ = ok_score.chart_scores(d, theta, mode, ref[name]["mse"], primary, validation=False)
            for split, score in primary_losses.items():
                np.testing.assert_allclose(score["mix"], r["losses"][split]["mix"], rtol=1.e-8, atol=1.e-12)
        validation = b22_fit.inputs(args.validation, args.validation_grades / (name + ".exr"),
                                    args.profile, mode, "photo", 512)
        scores, _, _ = ok_score.chart_scores(d, theta, mode, ref[name]["mse"], validation, validation=True)
        r["losses"].update(scores)
        r.pop("optimizer", None)
    row["landmarks"] = row["layout"]
    replay = ok_pair.replay_models(args, ref, {k: row}, {k: fits}, detailed=True,
                                   designs={k: d}, parameters=sh.parameters)
    totals = ok_report._aggregate(row["fits"])
    row["uniform"] = totals["both"]["uniform_validation"]["mix"]
    row["historical_failures"] = row["fit"]["reasons"] + row["probe"]["failures"]
    return dict(id=k, inputs=ref, model=row, replay=replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "base", "chart", "validation", "primary-grades", "validation-grades", "profile"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--fits", type=Path)
    p.add_argument("--lane", type=int, required=True)
    options = p.parse_args()
    run.save(options.output_dir, evaluate(options))
