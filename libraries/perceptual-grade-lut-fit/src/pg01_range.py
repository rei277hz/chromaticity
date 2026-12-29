"""Training-only PG 0.1 Linear range trials, followed by frozen chart replay."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b22_fit as fit, chart_fit, linear
from . import pg01_matrix as matrix, pg01_model as model, pg01_solver as solver


def _physical_snapshot(d, mode, record, cost, label, *, slider=True):
    theta = fit.winner(d, mode, record, fit.provenance(d, record["provenance"]["inputs"], slider=slider))
    transform = np.asarray(linear.linear_matrix(theta[:9], d.linear_axes))
    unit = np.asarray(record["fit"]["unit"])
    loss = record["fit"]["loss"]
    return dict(matrix=transform.tolist(), nonlinear=unit[9:].tolist(), lane=label,
                loss=loss, objective=loss + cost.penalty(unit)[0], decomposition=matrix.decompose(transform))


def _matched_slider(search, pilot, steps, normalizer, *, penalize):
    """Use the same starting points and pilot weight for both slider objectives."""
    d, mode = search.design, search.mode
    starts = [(d, i, np.asarray(r["best_unit"])) for i, r in enumerate(pilot["starts"])]
    reserve = b10_fit.grade_reserve if penalize else lambda d, mode, scale: solver.reserve(d, scale)
    return b10_fit.solve(
        d, mode, {mode: (search.rows, normalizer)}, search.workers, (len(starts), steps), fit.TRAVEL_WEIGHT,
        lambda *_: starts, backend_factory=model.Backend, reserve_factory=reserve)[mode]


def _admissible(candidate, domain):
    info = candidate["decomposition"]
    return not info["reasons"] and matrix.contains(info["values"], domain)


def _paired(candidates, domain):
    """A solution in the smaller domain is available to both arms, whatever found it."""
    return min((c for c in candidates if _admissible(c, domain)), key=lambda row: row["objective"])


def _domain(indices, upper):
    return matrix.Domain(*(tuple(b if i in indices else a for i, (a, b) in enumerate(zip(base, wide)))
                           for base, wide in zip(matrix.PRODUCT, upper)))


def refit(search, seeds, steps, scale, label, work, *, indices=(), wide=matrix.EXPANDED):
    domain = _domain(indices, wide)
    for _ in range(5):
        units = [solver.unit_for(row, domain, warm=True) for row in seeds]
        records, _, stats = search.run(units, steps, scale, domain=domain, lane=label)
        rows = [solver.snapshot(record, domain) for record in records]
        work.append(dict(lane=label, domain=domain, starts=stats))
        if not all(_admissible(r, domain) for r in rows):
            raise ValueError("A constrained candidate failed decomposition")
        expanded = _domain(indices, matrix.expand(domain, [r["decomposition"]["values"] for r in rows]))
        if expanded == domain:
            return rows, domain
        domain, seeds = expanded, rows
    raise ValueError("Expanded Linear bounds remain active after repeated refits")


def train(search, info, steps, files):
    d, mode = search.design, search.mode
    xy, slider, standard = (run.read(Path(path)) for path in files)
    if any(r["provenance"]["inputs"] != info or r["fit_steps"] != steps for r in (xy, slider, standard)):
        raise ValueError("Mismatched chart, profile or budget")
    normalizer = standard["fit"]["normalizer"]
    scale = fit.TRAVEL_WEIGHT * normalizer
    cost = solver.reserve(d, scale)
    trials = dict(xy=_physical_snapshot(model.pivot_study_design(pivot=.36), mode, xy, cost, "xy"),
                  slider=_physical_snapshot(d, mode, slider, cost, "slider"),
                  standard=_physical_snapshot(d, mode, standard, cost, "standard", slider=False),
                  free=standard["linear"]["free"])
    for key, penalize in (("matched_slider", True), ("no_linear_penalty", False)):
        result = _matched_slider(search, slider["pilot"], steps, normalizer, penalize=penalize)
        trials[key] = _physical_snapshot(d, mode, dict(slider, fit=result), cost, key)

    # The direct and historical winners can give different local minima.
    # Reuse their physical matrices across both domains before attributing a loss to travel.
    work = []
    seeds = [trials["standard"], trials["xy"]]
    candidates = list(trials.values())
    eligible = tuple(range(7))  # Both headings already cover a complete turn.
    current, _ = refit(search, seeds, steps, scale, "current", work)
    wide, domain = refit(search, seeds, steps, scale, "wide", work, indices=eligible)
    candidates.extend(current + wide)
    trials["current"] = _paired(candidates, matrix.PRODUCT)
    trials["wide"] = _paired(candidates, domain)
    # Confirmation is decided entirely on training results, before either test split is loaded.
    if trials["wide"]["objective"] < trials["current"]["objective"]:
        seeds = [trials["current"], trials["wide"]]
        repeat, _ = refit(search, seeds, steps, scale, "current_repeat", work)
        broad, domain = refit(search, seeds, steps, scale, "wide_repeat", work, indices=eligible, wide=domain)
        # Compare the new solves from matched seeds. Retain their starts via the
        # optimizer and share any reachable improvements across both domains.
        pool = repeat + broad
        trials["current_repeat"] = _paired(pool, matrix.PRODUCT)
        trials["wide_repeat"] = _paired(pool, domain)
        names = sorted(set(trials["wide"]["decomposition"]["violations"]) |
                       set(trials["wide_repeat"]["decomposition"]["violations"]))
        for name in names:
            key = "only_" + name
            index = linear.NAMES.index(name)
            attempts, single = refit(search, seeds, steps, scale, key, work, indices=(index,), wide=domain)
            trials[key] = _paired([trials["current_repeat"], *attempts], single)
    return dict(steps=steps, normalizer=normalizer, trials=trials, work=work,
                fallback=standard["linear"]["fallback"], direct_work=standard["fit"]["work"],
                pilot_work=standard["pilot"]["work"])


def replay(search, data, chart, validation):
    """Replay every frozen winner using its matrix exactly once, including out-of-domain fits."""
    d, mode = search.design, search.mode
    cache = {}
    for label, trial in data["trials"].items():
        matrix_xyz = np.asarray(trial["matrix"])
        point = np.r_[d.origin[:9], trial["nonlinear"]]
        if not d.certified(d.warp_values(point)):
            raise ValueError("Uncertified nonlinear control vector")
        theta = np.array(model.decode(point, d.mask(mode), d))
        theta[:9] = d.reset[:9]
        key = (matrix_xyz.tobytes(), theta.tobytes())
        if key not in cache:
            losses = {}
            for (source, target, mass, _), external in ((chart, False), (validation, True)):
                # Transform XYZ first. The ordinary Grade then has identity Linear.
                transformed = replace(source, pixels=source.pixels @ matrix_xyz.T)
                losses.update(fit.score(d, mode, theta, transformed, target, mass, validation=external))
            cache[key] = losses
        losses = cache[key]
        if not np.isclose(losses["fit"], trial["loss"], rtol=1.e-6, atol=1.e-9):
            raise ValueError(f"{label} training replay mismatch {losses['fit']} vs {trial['loss']}")
        trial.update(losses=losses, theta=theta.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "validation", "validation-grade", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--budget", action="append", nargs=4, required=True)
    args = parser.parse_args()
    workers = run.pin(args.lane, 9)
    chart = fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    rows = chart_fit.training_inputs(*chart[:3], args.mode)
    search = solver.Search(model.design(), args.mode, rows, workers)
    budgets = [train(search, chart[3], int(steps), files) for steps, *files in args.budget]
    validation = fit.inputs(args.validation, args.validation_grade, args.profile, args.mode, "photo", 512)
    if validation[3]["grade"] != chart[3]["grade"] or validation[3]["chart_sha256"] == chart[3]["chart_sha256"]:
        raise ValueError("Mismatched validation grade")
    for data in budgets:
        replay(search, data, chart, validation)
    run.save(args.output_dir, dict(grade=chart[3]["grade"], mode=args.mode, inputs=chart[3],
                                   validation=validation[3], budgets=budgets))


if __name__ == "__main__":
    main()
