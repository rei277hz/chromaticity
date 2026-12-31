"""Freeze control usability and paired 256 decisions before any independent validation."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, jmh_decide, jmh_shadow_select, linear
from . import pg012_chart as model, pg012_chart_probe as probe


def load_fits(folder, inputs, space, positions, *, count=4, steps=500):
    fits = {}
    for item in inputs:
        name = item["grade"]
        record = run.read(folder / (name + ".json"))
        solver = record["optimizer"]
        if (record["inputs"] != item or record["space"] != space or record["positions"] != list(positions)
                or record["steps"] != steps or record["mode"] != item["mode"] or record["grade"] != name
                or any(len(solver[k]["work"]) != count for k in ("pilot", "fit"))
                or len(solver["linear"]["fallback"]["work"]) != 2):
            raise ValueError("Changed chart, budget, controls or grade")
        fits[name] = record
    if len(fits) != 9 or sorted(r["mode"] for r in fits.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Incomplete comparison")
    return fits


def chart_data(args, fits, validation=False):
    for name, (settings, display) in probe.looks(fits).items():
        grade = {"reset": "ev0-rgc-5219", "mixed": "ev0-2383fix"}.get(name, name)
        mode = "aces" if display else "xyz"
        folder, chart = (args.validation_grades, args.validation) if validation else (args.grades, args.chart)
        data = b22_fit.inputs(chart, folder / (grade + ".exr"), args.profile, mode, "photo",
                              512 if validation else 256)
        pixels, _, mass, info = data
        if not validation and fits[grade]["inputs"] != info:
            raise ValueError("Changed photographic chart")
        scene = pixels.pixels @ linear.XYZ_D65_TO_AP1.T
        if validation:
            weights = {"validation": mass}
        else:
            weights = {"train": mass * ~pixels.holdout, "holdout": mass * pixels.holdout}
        yield name, settings, display, scene, weights


def assess(d, args, fits):
    probes = {name: probe.measure(d, settings, display, scene, mass)
              for name, settings, display, scene, mass in chart_data(args, fits)}
    return probe.summarize(probes)


def assessment(args):
    grid = run.read(args.grid)
    if args.slot >= len(grid["next"]):
        return dict(unused=True)
    item = grid["next"][args.slot]
    positions = item["positions"]
    d = model.design(grid["space"], positions)
    fits = load_fits(args.fits, grid["inputs"], d.variant, positions)
    return dict(**item, regional=jmh_decide.regional(d), fits=fits, usability=assess(d, args, fits))


def judge(item, baseline):
    fits = item["fits"]
    for k, row in fits.items():
        if (row["inputs"] != baseline[k]["inputs"] or row["ungraded_mse"] != baseline[k]["ungraded_mse"]
                or row["space"] != baseline[k]["space"]):
            raise ValueError("Unequal grade inputs or training normalizers")
    stats = jmh_shadow_select.summary(list(fits.values()), list(baseline.values()))
    reasons = item["usability"]["failures"].copy()
    if stats["mean"] > 2. + 1.e-12:
        reasons.append("mean regression")
    if stats["worst"] > 10. + 1.e-12:
        reasons.append("worst regression")
    geometry = item["regional"]
    if not geometry["valid"] or np.any(np.asarray(geometry["widths"]) <= jmh_decide._WIDTHS + 1.e-12):
        reasons.append("regional shape")
    return dict(stats, reasons=reasons)


def rank(models):
    eligible = [k for k, m in models.items() if not m["decision"]["reasons"]]

    def pressure(k):
        s = models[k]["decision"]
        return s["grade_hits"] + s["blocked"]

    def closest(k):
        s = models[k]["decision"]
        return (len(s["reasons"]), max(0., s["mean"] - 2.) + max(0., s["worst"] - 10.), s["mean"], k)

    def preference(k):
        r = models[k]
        return (r["decision"]["output_hits"], len(r["fine"]), len(r["refined"]), not r["grey"],
                r["decision"]["mean"], k)

    selected = None
    if eligible:
        low = min(map(pressure, eligible))
        group = [k for k in eligible if pressure(k) == low]
        best = min(models[k]["decision"]["mean"] for k in group)
        selected = min((k for k in group if models[k]["decision"]["mean"] <= best + 1.), key=preference)
    return selected, sorted(models, key=closest)


def decide(args):
    prior = run.read(args.prior) if args.prior else None
    if prior and prior["selected"] is not None:
        return prior
    reference = run.read(args.fixed)
    inputs = reference["inputs"]
    positions = reference["next"][0]["positions"]
    baseline = load_fits(args.baseline, inputs, reference["space"], positions)
    models = prior["models"] if prior else {}
    for i, part in enumerate(args.row):
        row = run.read(part)
        if not row.get("unused"):
            stage = "support" if "support_origin" in row else "local" if prior else "grid"
            key = f"{stage}-{i}"
            if key in models:
                raise ValueError(f"Duplicate rounding candidate {key}")
            models[key] = dict(row, decision=judge(row, baseline))
    if not models:
        raise ValueError("Empty grid search")
    selected, ranking = rank(models)
    return dict(space=reference["space"], inputs=inputs, models=models, selected=selected, ranking=ranking,
                refined=bool(prior))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slot", type=int)
    for arg in ("profile", "chart", "grades", "grid", "fits", "output-dir", "baseline", "prior", "fixed"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--row", type=Path, action="append")
    args = p.parse_args()
    run.pin(args.slot or 0, 8)
    run.save(args.output_dir, decide(args) if args.row else assessment(args))


if __name__ == "__main__":
    main()
