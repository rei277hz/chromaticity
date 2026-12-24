"""Lock convergence budgets on training data, then score the locked winners on holdout."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import chart_fit, chart_weights, control_convergence as bench, control_curvature as solver
from . import control_protection as study, control_toning_search as search, control_toning_select as trials
from . import full, full_search, linear, optimizer, xyz


MIN_SPEEDUP = 1.5
MAX_MEAN = .5
MAX_WORST = 2.
COSTS = ("iterations", "evaluations", "backtracks", "certificate_rejections", "nonfinite_trials",
         "curvature_evaluations", "curvature_seconds", "damping_retries", "seconds")
TRACE = (*COSTS, "jax_loss", "projected_gradient")


def read_action(path, name, design, grade, source, profile, mode, training_rows):
    data = json.loads(path.read_text())
    limit = bench.LIMITS[name]
    expected = search.metadata(grade, source, profile, mode, [design], starts=study.STARTS)
    expected.update(solver=name, max_iterations=limit, training_rows=training_rows)
    for k, value in expected.items():
        if data[k] != value:
            raise ValueError(f"Mismatched {k} in {path}")
    jobs = search.tasks([design], mode, starts=study.STARTS)
    for (_, i, z), record in zip(jobs, data["records"], strict=True):
        if (record["start"] != i or record["solver"] != name or record["design"] != design.key
                or record["max_iterations"] != limit or not 0 <= record["iterations"] <= limit
                or not np.array_equal(record["initial_unit"], z)):
            raise ValueError(f"Unmatched starting point in {path}")
        if [p["iterations"] for p in record["trace"]] != [c for c in bench.CHECKPOINTS if c <= record["iterations"]]:
            raise ValueError(f"Invalid checkpoint sequence in {path}")
        previous = np.inf
        for point in [*record["trace"], record]:
            x = np.asarray(point["best_unit"])
            if (x.shape != z.shape or not np.all((0. <= x) & (x <= 1.))
                    or not study.PARENT.certified(study.PARENT.warp_values(x))
                    or not np.isfinite([point[k] for k in TRACE]).all()
                    or point["jax_loss"] > previous or point["jax_loss"] < 0.
                    or point["backtracks"] != point["evaluations"] - point["iterations"] - 1):
                raise ValueError(f"Invalid trial at start {i} in {path}")
            previous = point["jax_loss"]
    return data


def checkpoint(record, budget):
    """Include unsuccessful final attempts only when the requested budget would run them."""
    if record["iterations"] < budget or budget == record["max_iterations"]:
        return record
    return record["trace"][bench.CHECKPOINTS.index(budget)]


def aggregate(records, reset, budget):
    points = [checkpoint(r, budget) for r in records]
    cost = {k: sum(p[k] for p in points) for k in COSTS}
    start = min(range(len(points)), key=lambda i: points[i]["jax_loss"])
    loss = points[start]["jax_loss"]
    if reset <= loss:
        start, loss = None, reset
    return dict(cost, start=start, loss=loss,
                median_gradient=float(np.median([p["projected_gradient"] for p in points])))


def quality(changes):
    mean, worst = float(np.mean(changes)), max(changes)
    # Multiplication by 100 can place an exact 2% change just above 2.
    return {"mean_pct": mean, "worst_pct": worst,
            "pass": mean <= MAX_MEAN + 1.e-12 and worst <= MAX_WORST + 1.e-12}


def compare(current, reference, field):
    results = {}
    for design, grades in current.items():
        changes = {}
        for grade, row in grades.items():
            base = reference[design][grade][field]
            if base <= 0.:
                raise ValueError("Relative loss requires positive reference losses")
            changes[grade] = 100. * (row[field] / base - 1.)
        results[design] = dict(quality(list(changes.values())), grades=changes)
    return results


def summarize(actions, reset, budget):
    designs = {
        key: {grade: aggregate(data["records"], reset[grade], budget) for grade, data in grades.items()}
        for key, grades in actions.items()
    }
    totals = {k: sum(r[k] for grades in designs.values() for r in grades.values()) for k in COSTS}
    return dict(totals, budget=budget, designs=designs)


def lock(actions, reset):
    """One common budget per method, chosen without scoring any holdout colors."""
    curves = {name: [summarize(groups, reset, b) for b in bench.CHECKPOINTS if b <= bench.LIMITS[name]]
              for name, groups in actions.items()}
    reference = curves[bench.REFERENCE][-1]
    selected = {}
    for name, curve in curves.items():
        for row in curve:
            row["training"] = compare(row["designs"], reference["designs"], "loss")
            row["speedup"] = reference["seconds"] / row["seconds"]
            row["train_pass"] = all(q["pass"] for q in row["training"].values())
        # When even the maximum budget falls short, show its result for diagnosis.
        # Never try a different budget after scoring holdout.
        selected[name] = (reference if name == bench.REFERENCE else
                          next((r for r in curve if r["budget"] and r["train_pass"]), curve[-1]))
    return selected, curves


def qualify(selected):
    reference = selected[bench.REFERENCE]
    eligible = []
    for name, row in selected.items():
        row["holdout"] = compare(row["designs"], reference["designs"], "holdout")
        if name == bench.REFERENCE:
            continue
        row["checks"] = {
            "training": row["train_pass"],
            "holdout": all(q["pass"] for q in row["holdout"].values()),
            "speed": row["speedup"] >= MIN_SPEEDUP,
            "fewer_steps": row["iterations"] < reference["iterations"],
            "finite": row["nonfinite_trials"] == 0,
        }
        if all(row["checks"].values()):
            eligible.append(name)
    return min(eligible, key=lambda name: selected[name]["seconds"], default=None)


def replay(actions, selected, targets, source, weights):
    """Verify each locked solution on the full chart. No reselection on holdout."""
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    fit, holdout = source.halves()
    for design in bench.DESIGNS:
        for grade, (mode, pixels) in targets.items():
            target = chart_fit.target_coordinates(pixels, mode)
            active = design.mask(mode)
            decode = jax.jit(partial(study.decode, active=active, design=design))

            def evaluate(theta, loss):
                output, coords = study.render(theta, scene, mode=mode, design=design)
                residual = np.asarray(coords) - target
                if (not np.isfinite(output).all() or not np.isfinite(residual).all()
                        or not np.isclose(optimizer.replay_loss(residual[fit], weights[fit]), loss,
                                          rtol=1.e-6, atol=1.e-9)):
                    raise ValueError(f"Invalid training replay for {grade} / {design.key}")
                return optimizer.replay_loss(residual[holdout], weights[holdout])

            for name, row in selected.items():
                winner = row["designs"][design.key][grade]
                if winner["start"] is None:
                    winner.update(holdout=evaluate(design.reset, winner["loss"]), settings=design.reset.tolist())
                for record in actions[name][design.key][grade]["records"]:
                    point = checkpoint(record, row["budget"])
                    unit = np.asarray(point["best_unit"])
                    theta = np.array(decode(unit), copy=True)
                    theta[full.WARP] = study.PARENT.warp_values(unit)
                    if (not np.isfinite(theta).all() or not np.array_equal(theta[~active], design.reset[~active])
                            or not study.PARENT.certified(theta[full.WARP])):
                        raise ValueError(f"Invalid solution for {grade} / {design.key}")
                    loss = evaluate(theta, point["jax_loss"])
                    if record["start"] == winner["start"]:
                        winner.update(holdout=loss, settings=theta.tolist())


def compact(data):
    records = data["records"]
    return {
        "timing": data["cpu_usage"],
        "traces": [
            {"start": r["start"], "termination": r["termination"],
             "gradient_compile_seconds": r["gradient_compile_seconds"],
             "curvature_compile_seconds": r["curvature_compile_seconds"],
             "points": [[p[k] for k in TRACE] for p in r["trace"]], "final": [r[k] for k in TRACE]}
            for r in records
        ],
    }


def main():
    from . import control_convergence_html as html
    parser = argparse.ArgumentParser(description=__doc__)
    trials.add_common(parser)
    for name in bench.LIMITS:
        parser.add_argument("--" + name, dest=name, type=Path, required=True)
    args = parser.parse_args()
    if len(dict(args.target)) != 8 or len(args.target) != 8:
        raise ValueError("Expected eight distinct benchmark grades")
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    actions = {name: {d.key: {} for d in bench.DESIGNS} for name in bench.LIMITS}
    targets, reset, hashes = {}, {}, {}
    for grade, mode in args.target:
        path = args.grades / (grade + ".exr")
        pixels = xyz.read_image(path, source.size)
        targets[grade] = mode, pixels
        scene, target, mass = chart_fit.training_inputs(source, pixels, weights, mode)
        _, coords = study.render(study.BASELINE.reset, scene, mode=mode, design=study.BASELINE)
        reset[grade] = optimizer.replay_loss(np.asarray(coords) - target, mass)
        for i, design in enumerate(bench.DESIGNS):
            for name in actions:
                file = getattr(args, name) / f"{grade}-{i}.json"
                data = read_action(file, name, design, path, source, profile, mode, len(scene))
                actions[name][design.key][grade] = data
                hashes[grade] = data["target_sha256"]
    selected, curves = lock(actions, reset)
    replay(actions, selected, targets, source, weights)
    fastest = qualify(selected)
    choice = None if fastest is None else {"solver": fastest, "max_iterations": selected[fastest]["budget"]}
    report = {
        "choice": choice, "selected": selected, "curves": curves, "reset": reset, "limits": bench.LIMITS,
        "training_rows": len(scene), "curvature_samples": solver.SAMPLES, "refresh": solver.REFRESH,
        "designs": {d.key: d.fields() for d in bench.DESIGNS}, "starts": study.STARTS,
        "seed": full_search.SEED,
        "chart_sha256": source.digest, "weights": profile, "grade_sha256": hashes, "modes": dict(args.target),
        "gate": {"mean_pct": MAX_MEAN, "worst_pct": MAX_WORST, "speedup": MIN_SPEEDUP},
        "columns": TRACE, "actions": {
            name: {key: {g: compact(data) for g, data in grades.items()} for key, grades in designs.items()}
            for name, designs in actions.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, value in (("report", report), ("choice", choice)):
        (args.output_dir / (filename + ".json")).write_text(json.dumps(value, allow_nan=False) + "\n")
    (args.output_dir / "index.html").write_text(html.page(report))


if __name__ == "__main__":
    main()
