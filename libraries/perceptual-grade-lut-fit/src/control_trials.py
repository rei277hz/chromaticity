"""Read matched study trials and select the Density follow-up using training data alone."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import chart_fit, chart_weights, control_density as density, control_model, control_search
from . import control_warp_tone, full, full_search, optimizer, xyz


def load_records(directory, grade, mode, source, profile, model=control_model, batches=None):
    """Check provenance and completeness before comparing paired searches."""
    expected = {
        "target": grade.name, "target_sha256": sha256(grade.read_bytes()).hexdigest(),
        "mode": mode, "chart_sha256": source.digest, "weights_sha256": profile["weights_sha256"],
        "start_count": model.STARTS, "seed": full_search.SEED,
        "max_iterations": full_search.MAX_ITERATIONS,
    }
    if batches is None:
        batches = control_search.batches(model)
    trials = [d for group in batches.values() for d in group]
    records = {d.key: [] for d in trials}
    usage = {}
    for lightness, group in batches.items():
        path = directory / f"{grade.stem}-{lightness}.json"
        data = json.loads(path.read_text())
        designs = {d.key: asdict(d) for d in group}
        controls = list(control_search.names(model, group[0]))
        for field, value in dict(expected, lightness=lightness, designs=designs, controls=controls).items():
            if data[field] != value:
                raise ValueError(f"{path} has mismatched {field}")
        usage[lightness] = data["cpu_usage"]
        for record in data["records"]:
            if record["design"] not in designs:
                raise ValueError(f"Unexpected design in {path}")
            records[record["design"]].append(record)

    points = model.initial_points(mode)
    for design in trials:
        active = design.mask(mode)
        starts = records[design.key]
        starts.sort(key=lambda r: r["start"])
        if [r["start"] for r in starts] != list(range(model.STARTS)):
            raise ValueError(f"Incomplete or duplicate starts for {grade.name} / {design.key}")
        for point, record in zip(points, starts, strict=True):
            if not np.array_equal(record["initial_unit"], control_search.initial(model, design, mode, point)):
                raise ValueError(f"Unmatched initial coordinates for {grade.name} / {design.key}")
            if not control_search.fixed_correct(model, design, np.asarray(record["settings"]), active):
                raise ValueError(f"Incorrect fixed settings for {grade.name} / {design.key}")
            if model is control_warp_tone:
                values = design.warp_values(np.asarray(record["best_unit"]))
                if not design.certified(values) or not np.array_equal(
                        values, np.asarray(record["settings"])[full.WARP]):
                    raise ValueError(f"Invalid Warp replay for {grade.name} / {design.key}")
    return records, usage


def evaluate(theta, scene, mode, model=control_model, **options):
    pixels, coords = map(np.asarray, model.render(np.asarray(theta), scene, mode=mode, **options))
    if not np.isfinite(coords).all() or not np.isfinite(pixels).all():
        raise FloatingPointError("Nonfinite fitted chart")
    return pixels, coords


def training_losses(records, scene, target, weights, mode):
    def loss(design, settings):
        _, coords = evaluate(settings, scene, mode, density, **design.options())
        return optimizer.replay_loss(coords - target, weights)

    reset = loss(density.BASELINE, density.RESET)
    return {d.key: min(reset, *(loss(d, r["settings"]) for r in records[d.key]))
            for d in density.DESIGNS}


def select_parents(losses):
    """Normalize within each grade so harder looks cannot dominate selection."""
    table = {}
    for design in density.DESIGNS:
        changes = [100. * (grade[design.key] / grade[density.BASELINE.key] - 1.)
                   for grade in losses.values()]
        table[design.key] = {
            "mean_change_pct": float(np.mean(changes)), "xyz_controls": int(design.mask("xyz").sum()),
        }

    def choose(minimal):
        keys = [d.key for d in density.DESIGNS if (d.response == "minimal") == minimal]
        best = min(table[key]["mean_change_pct"] for key in keys)
        tied = [key for key in keys if table[key]["mean_change_pct"] < best + 1.]
        return min(tied, key=lambda key: (table[key]["xyz_controls"], table[key]["mean_change_pct"], key))

    return {
        "parents": [choose(True), choose(False)],
        "criterion": "Mean training loss change relative to Exposure with Slope, equal weight per grade. "
                     "Within each family prefer fewer controls if less than one percentage point behind.",
        "training_loss": losses, "training_ranking": table,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "profile", "grades", "search", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--target", nargs=2, action="append", required=True, metavar=("NAME", "MODE"))
    args = parser.parse_args()
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    losses = {}
    for name, mode in args.target:
        grade = args.grades / (name + ".exr")
        records, _ = load_records(args.search, grade, mode, source, profile, density)
        training = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        losses[name] = training_losses(records, *training, mode)
    selection = select_parents(losses)
    print("Density follow-up", *selection["parents"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "parents.json").write_text(json.dumps(selection, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
