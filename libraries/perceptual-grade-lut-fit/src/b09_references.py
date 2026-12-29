"""Re-audit frozen S3 and Peak fits with the same travel probes as B09."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b08_model as model, b09_audit, b09_starts, f9_replay, linear, xyz


_CODES = (b09_starts.S3, b09_starts.PEAK)
_LABELS = ("mode", "validation_retained", "validation_sha256")


def frozen(archive, index, replay=None):
    """Unpack the short report or use the fresh four-start replay of the same geometry."""
    code = _CODES[index]
    if archive["reference"] != _CODES[0] or tuple(archive["budget"]) != model.budget(2):
        raise ValueError("Expected the short B08 report")
    saved = archive["models"][code]
    design = model.Design.read(saved["effective_design"])
    starts, limit = model.budget(2 if replay is None else 4)
    if replay is None:
        targets = {grade: dict({k: t[k] for k in _LABELS}, values=t["orders"][code])
                   for grade, t in archive["targets"].items()}
        replay = dict(code=code, design=design.fields(), reset=saved["reset"], placement={}, targets=targets,
                      chart=archive["chart"], validation_chart=archive["validation_chart"], budget=archive["budget"])
    if (replay["code"] != code or design.key != code or replay["design"] != design.fields()
            or tuple(replay["budget"]) != (starts, limit) or replay["chart"] != archive["chart"]
            or replay["validation_chart"] != archive["validation_chart"]
            or replay["targets"].keys() != archive["targets"].keys()):
        raise ValueError(f"Mismatched B09 reference replay for {code}")
    for grade, row in replay["targets"].items():
        if (any(row[k] != archive["targets"][grade][k] for k in _LABELS)
                or set(row["values"]) != set(run.OBJECTIVES)):
            raise ValueError(f"Mismatched B09 reference grade for {code} / {grade}")
        for fit in row["values"].values():
            if (sorted(s["start"] for s in fit["starts"]) != list(range(starts))
                    or any(not 0 <= s["iterations"] <= limit for s in fit["starts"])):
                raise ValueError(f"Mismatched B09 reference starts for {code} / {grade}")
    return design, replay


def reaudit(args):
    archive = run.read(args.archive)
    rows = run.read(args.rows / f"{args.index}.json") if args.rows else None
    design, replay = frozen(archive, args.index, rows)
    source = xyz.load_chart(args.chart)
    grades = f9_replay._grades(args, source)
    if source.digest != replay["chart"] or grades.keys() != replay["targets"].keys():
        raise ValueError("Reference chart or grade list changed")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    backend = model.backend(design)
    for name, (mode, target, keep, weights) in grades.items():
        row = replay["targets"][name]
        if row["mode"] != mode:
            raise ValueError(f"Unexpected reference mode for {name}")
        for w in run.OBJECTIVES:
            fit = row["values"][w]
            audit = b09_audit.audit(design, backend, mode, fit, scene, target, keep,
                                    weights[w][keep], ~source.holdout[keep])
            # The audit checks training loss. Confirm its holdout and both
            # physical regional displacements before retiring the old records.
            if not np.isclose(audit["base"]["holdout"], fit["holdout"][w]["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError(f"Changed reference holdout for {name} / {w}")
            for i in design.regional_indices:
                key = design.names()[i]
                if not np.isclose(audit["controls"][key]["midpoint"], fit["audit"]["controls"][key]["midpoint"],
                                  rtol=0., atol=1.e-12):
                    raise ValueError(f"Changed {key} response for {name} / {w}")
            fit["audit"] = audit
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "rows", "chart", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=key != "rows")
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run.pin(args.index + (2 if args.rows else 0), 4)
    run.save(args.output_dir, reaudit(args))


if __name__ == "__main__":
    main()
