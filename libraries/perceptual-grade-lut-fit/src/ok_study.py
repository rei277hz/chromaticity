"""Aggregate frozen working-space comparisons and their numerical audits."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, b02_color, ok_behavior, ok_jmh_audit, ok_model, ok_pair, ok_place
from . import ok_report, ok_space, ok_train, pg01_matrix, pg01_model, pg01_spec


def landmarks(d):
    heights = np.array(d.layout)
    fractions = jnp.array(d.layout[9:13])
    # The inverse position formula can leave a rounding residual at black.
    heights[9:13] = np.where(fractions == 0., 0., b02_color.height(fractions, d.layout[13]))
    levels = np.asarray(ok_model.nits(heights, d.space))
    return {name: dict(native=d.layout[i], nits=None if i == 8 else float(levels[i]),
                       ev=None if i == 8 or levels[i] <= 0. else float(np.log2(levels[i] / pg01_spec.REFERENCE)))
            for i, name in enumerate(ok_place.NAMES)}


def check_placement(search):
    """Audit the Linear controls used to select the layout before scoring fresh fits."""
    for settings in search["best"]["units"]:
        values = pg01_matrix.from_unit(np.asarray(settings[:9]), xp=np)
        if not pg01_matrix.contains(values) or not pg01_matrix.safe(pg01_matrix.matrix_from_values(values)):
            raise ValueError(f'Unsafe Linear matrix in {search["space"]} placement')


def check_behavior(d, behavior):
    """Keep finite inverse errors visible without accepting invalid Grade geometry."""
    if not behavior["tone_monotone"]:
        raise ValueError(f"Nonmonotone Tone for {d.key}")
    for gamut, row in behavior["gamuts"].items():
        if row["negative"] or row["chroma_reversals"]:
            raise ValueError(f"Invalid {gamut} compression for {d.key}")
    if set(behavior["responses"]) != set(pg01_spec.CONTROL_NAMES) or any(
            not np.isfinite(r["rms"]) or r["rms"] <= 0. for r in behavior["responses"].values()):
        raise ValueError(f"Missing or invalid slider response for {d.key}")


def collect(audit, selections, scores, study=ok_train.FORMAT):
    continuous = study == ok_train.REFITS
    spaces = ok_train.REFIT_SPACES if continuous else ok_train.SPACES
    layouts = (True,) if continuous else (False, True)
    searches = {row["space"]: row for row in selections}
    if (len(selections) != len(spaces) or set(searches) != set(spaces)
            or len(scores) != len(layouts) * len(spaces) * 9):
        raise ValueError("Missing landmark selections or replay records")
    for space, search in searches.items():
        if search != ok_place.collect(space, search["seeds"], study):
            raise ValueError("Landmark selection did not replay")
        check_placement(search)
    inputs, models = {}, []
    for refit in layouts:
        for space in spaces:
            search = searches[space]
            d = ok_model.design(space, search["best"]["layout"] if refit else None)
            tag = "refit" if refit else "fixed"
            name = d.key if continuous or (space == "cam" and not refit) else d.key + " · " + tag
            rows = []
            for record in scores:
                stamp = record["provenance"]
                if stamp["space"] != space or stamp["refit"] != refit:
                    continue
                training = stamp["inputs"]
                grade = training["grade"]
                fingerprint = dict(training=training, validation=record["validation"], mse=stamp["ungraded_mse"])
                if (inputs.setdefault(grade, fingerprint) != fingerprint or training not in search["inputs"]
                        or stamp != ok_train.stamp(d, training, stamp["ungraded_mse"], refit, study)
                        or any(r["grade"] != grade or r["mode"] != training["mode"] for r in record["fits"])):
                    raise ValueError("Unmatched views, inputs, model, profile or metric weights")
                rows.extend(dict(r, fit_sha256=record["fit_sha256"]) for r in record["fits"])
            behavior = ok_behavior.measure(d)
            if continuous:
                check_behavior(d, behavior)
            models.append(dict(id=space + "-" + tag, name=name, space=space, layout=d.layout,
                               landmarks=landmarks(d), boundaries=search["best"]["boundaries"] if refit else [],
                               behavior=behavior, fits=rows))
    report = dict(format=study, metrics=ok_train.METRICS, view=pg01_model.VIEW,
                  pg_capacity_sha256=pg01_model.calibration_sha256(), inputs=inputs, placements=searches,
                  audit=audit, models=models)
    summary = ok_report.summarize_refits(report) if continuous else ok_report._summarize(report)
    report["recommendation"] = ok_report.refit_result(summary) if continuous else ok_report._result(summary)
    report["models"] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "report", "audit-refits", "report-refits"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--score", action="append", type=Path)
    parser.add_argument("--selection", action="append", type=Path)
    for key in ("chart", "profile", "validation"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--grades", nargs=2, action="append", type=Path)
    args = parser.parse_args()
    run.pin(0, 256)  # Use the same single CPU for all timing probes.
    if args.command == "audit":
        run.save(args.output_dir, ok_space.audit())
    elif args.command == "audit-refits":
        run.save(args.output_dir, dict(oklch=ok_space.audit(), jmh=ok_jmh_audit.audit()))
    else:
        study = ok_train.REFITS if args.command == "report-refits" else ok_train.FORMAT
        report = collect(run.read(args.audit), list(map(run.read, args.selection)),
                         list(map(run.read, args.score)), study)
        if study == ok_train.REFITS:
            report["replay"] = ok_pair.replay_refits(args, report)
        ok_report.write(args.output_dir, report)
        run.save(args.output_dir, report, "report.json")


if __name__ == "__main__":
    main()
