"""Audit two reversible deployments of one integrated Tone fit on the same frozen settings."""
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots as laws, alt_order_report as paired, alt_order_run as run
from . import balance_checks, balance_integrated as model, balance_pipeline, balance_replay as replay
from . import balance_table as tables, control_model, linear, warp_checks, warp_replay


@dataclass(frozen=True)
class Runtime:
    paired: bool

    @property
    def kind(self):
        return "paired-table" if self.paired else "inverse-table"

    def lookup(self, table):
        return partial(tables.tone, table=table, forward_table=self.paired)

    def advance(self, token, theta, rows, knots, design, choice, table, *, inverse=False):
        return model.advance(token, theta, rows, knots, design, choice, inverse=inverse, lookup=self.lookup(table))

    def grade(self, theta, scene, table, *, design, inverse=False, display=False):
        return model.grade(theta, scene, design=design, display=display, inverse=inverse, lookup=self.lookup(table))

    def cost(self, design, table):
        return replay.cost(design, model, lookup=self.lookup(table))

    def noniterative(self, design, table):
        fn = partial(self.grade, design=design, inverse=True)
        graph = jax.make_jaxpr(fn)(jnp.asarray(design.reset), jnp.zeros((1, 3)), table)
        return not balance_checks._has_iteration(graph)

    def screen(self, design, theta, scene, mode, weights, table, noniterative):
        checks = warp_checks.screen(design, theta, scene, mode, weights, backend=self, prepared=(table,),
                                   ramp=balance_pipeline.ramp, output=design.output, stress=balance_checks._stress)
        check = checks["open_roundtrip"]
        check["analytic_inverse"] = noniterative
        check["passed"] &= noniterative
        return balance_checks.hue_diagnostics(design, theta, checks)


INVERSE = Runtime(False)
PAIRED = Runtime(True)


def _maximum(values):
    values = list(values)
    return None if None in values else max(values)


def _padded(data):
    size = max(len(t.directory) for t in data.values())
    return {k: tables.pad(t, size) for k, t in data.items()}


def _quintic(settings, target):
    samples = [tables.quintic(t, target) for t in settings.values()]
    result = samples[0]
    return {"cells": result["cells"], "bytes": result["bytes"],
            "forward": _maximum(sample["forward"] for sample in samples),
            "passed": all(sample["passed"] for sample in samples),
            "cpu": result["cost"]["cpu"], "gpu": result["cost"]["gpu"]}


def _summary(runtime, audits, screens, attempts, quintic):
    def reads(forward, inverse):
        count = forward if runtime.paired else 0
        return dict(display=count, open=count, inverse=inverse)

    sample = next(iter(audits.values()))
    setup = max((a["setup"] for a in audits.values()), key=lambda work: work["bytes"])
    errors = ["inverse", "forward"] if runtime.paired else ["inverse"]
    return dict(cells=sample["cells"], bytes=setup["bytes"], setup=setup, tested_cells=list(attempts),
                reads=reads(4, 6), packed_fetches=reads(2, 4), dependent_reads=reads(1, 3),
                attempts=list(attempts.values()), quintic=quintic,
                fp32_error=_maximum(a["fp32"][k] for a in audits.values() for k in errors),
                elasticity_error=_maximum(a["fp32"]["elasticity" if runtime.paired else "inverse_elasticity"]
                                          for a in audits.values()),
                passed=all(s["lookup"]["passed"] for s in screens.values()))


@dataclass
class Deployment:
    profile: dict
    screens: dict
    costs: dict
    packed: dict


def select(design, settings, entries, scene, *, dense, sizes=tables.CELLS):
    """Use one resolution per implementation across all grades and both objectives.

    Skip expensive full-pipeline replays when even a scalar value check has
    failed. Retain the last deployable resolution for diagnostic rows.
    """
    target = laws.knots(design.locations)[0]
    quintic = _quintic(settings, target)
    attempts = {r: {} for r in (PAIRED, INVERSE)}
    selected = {}
    last = None

    def check(runtime, data, *, final):
        fp64, packed, audits = data
        achieved = {}
        example = next(iter(fp64.values()))
        noniterative = runtime.noniterative(design, example)
        for key, table in _padded(fp64).items():
            grade, objective = key
            trial, _, keep, weights = entries[grade]
            checks = runtime.screen(design, settings[key], scene[keep], trial["mode"], weights[objective][keep],
                                    table, noniterative)
            audit = audits[key]
            scalar = audit["paired_passed" if runtime.paired else "inverse_passed"]
            # The round trip on the actual chart can be more demanding
            # than scalar Tone, e.g. after undoing Linear at small values.
            full = checks["tone"]["passed"] and checks["open_roundtrip"]["passed"]
            checks["lookup"] = dict(passed=bool(scalar and full), scalar=scalar, full=full,
                                    fp32_limit=tables.SCALAR_LIMIT, fp64_limit=tables.ROUNDTRIP_LIMIT)
            achieved[key] = checks
        cells = len(example.values) - 1
        attempts[runtime][cells]["full_failures"] = sum(not s["lookup"]["full"] for s in achieved.values())
        profile = _summary(runtime, audits, achieved, attempts[runtime], quintic)
        if profile["passed"] or final:
            sample = next(iter(packed.values()))
            profile["remap"] = {key: tables.remap_cost(sample, inverse=(key == "inverse"))
                                for key in ("forward", "inverse")}
            for key, checks in achieved.items():
                checks["lookup"]["audit"] = audits[key]
            selected[runtime] = Deployment(profile, achieved, runtime.cost(design, sample),
                                           _padded(packed) if runtime.paired else {})

    for cells in sizes:
        if len(selected) == 2:
            break
        try:
            fp64 = {k: tables.build(theta, target, cells) for k, theta in settings.items()}
            packed = {k: tables.build(theta, target, cells, dtype=np.float32) for k, theta in settings.items()}
        except ValueError as exc:
            for runtime in attempts.keys() - selected.keys():
                attempts[runtime][cells] = {"cells": cells, "unavailable": str(exc)}
            continue
        audits = {k: tables.audit(settings[k], target, table, dense=dense) for k, table in fp64.items()}
        last = fp64, packed, audits
        for runtime in (PAIRED, INVERSE):
            if runtime in selected:
                continue
            field = "paired_passed" if runtime.paired else "inverse_passed"
            failed = sum(not a[field] for a in audits.values())
            attempts[runtime][cells] = {"cells": cells, "scalar_failures": failed}
            if failed == 0 or cells == sizes[-1]:
                check(runtime, last, final=cells == sizes[-1])
    if last is None:
        raise ValueError(f"No representable integrated Tone table for {design.key}")
    if len(selected) < 2:
        # Some larger tables can fail at construction because of rounded
        # endpoint collisions. A smaller failed table stays diagnostic.
        for runtime in attempts.keys() - selected.keys():
            check(runtime, last, final=True)
    return selected


@partial(jax.jit, static_argnames=("mode", "design"))
def _render(theta, scene, table, *, mode, design):
    rgb = PAIRED.grade(theta, scene, table, design=design, display=mode == "aces")
    return control_model.score_rgb(rgb, mode)[1]


def score(args, initial, frozen=None):
    """Train analytically, then measure both deployments without moving any setting."""
    source, design, info, units, entries, budget = replay.prepare(args, initial, frozen, backend=model)
    keys = [(grade, k) for grade in entries for k in run.OBJECTIVES]
    settings = {key: model.decode(np.asarray(unit), design.mask(entries[key[0]][0]["mode"]), design)
                for key, unit in zip(keys, units, strict=True)}
    refined = args.validation is not None
    deployed = select(design, settings, entries, source.pixels @ linear.XYZ_D65_TO_AP1.T, dense=refined)
    scores, errors = {key: {} for key in keys}, {key: {} for key in keys}

    def compare(grade, objective, mode, chart, scene, keep, photo, target, coords, *, validation):
        key = grade, objective
        prediction = _render(settings[key], scene, deployed[PAIRED].packed[key], mode=mode, design=design)
        prediction = np.asarray(prediction)[keep]
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite lookup replay for {design.key} / {grade} / {objective}")
        delta = np.linalg.norm(prediction - np.asarray(coords)[keep], axis=1)
        if not validation:
            delta = delta[chart.halves()[1][keep]]
        prefix = "validation_" if validation else ""
        errors[key][prefix + "max_delta_e"] = float(delta.max())
        errors[key][prefix + "mean_delta_e"] = float(delta.mean())
        residual = np.zeros_like(scene)
        residual[keep] = prediction - target
        if validation:
            scores[key]["validation"] = paired.statistics(residual, keep, photo, keep)
            scores[key]["validation_regions"] = warp_replay.region_stats(
                chart, residual, keep, photo if objective == "photo" else keep)
        else:
            for label, half in zip(("fit", "holdout"), chart.halves(), strict=True):
                scores[key][label] = paired.statistics(residual, keep, photo, half)
            scores[key]["loss"] = scores[key]["fit"][objective]["loss"]

    # Verify the analytic training scores against their original optimizer
    # logs. Compare both deployments on the identical filtered chart rows.
    analytic = paired.replay(
        args, source, design, info, units, entries, backend=model, screens=lambda *_: {},
        physical=model.physical, curves=balance_checks.curves if refined else None,
        region_stats=warp_replay.region_stats, compare=compare)
    variants = []
    for runtime in (INVERSE, PAIRED):
        deployment = deployed[runtime]
        row = deepcopy(analytic)
        row.update(code=design.key + "-" + runtime.kind, starts=budget[0], max_iterations=budget[1],
                   costs=deployment.costs)
        row["design"].update(fit_key=design.key, implementation=runtime.kind, table=deployment.profile)
        for key in keys:
            grade, objective = key
            fit = row["targets"][grade]["values"][objective]
            checks = deployment.screens[key]
            if runtime.paired:
                fit.update(scores[key])
            fit["screens"] = checks
            fit["passed"] = all(s["passed"] for s in checks.values())
            fit["lookup"] = dict(errors[key] if runtime.paired else dict.fromkeys(errors[key], 0.),
                                 audit=checks["lookup"].pop("audit"))
        variants.append(row)
    return {"variants": variants}


def main():
    args = replay.arguments(__doc__)
    run.pin(args.batch, 12 if args.validation else 32)
    selection = run.read(args.selection) if args.selection else None
    d = model.Design.read(selection["next"][args.batch]) if selection else model.ORDERS[args.batch]
    frozen = selection["placement"][d.key] if args.validation else None
    run.save(args.output_dir, score(args, d, frozen))


if __name__ == "__main__":
    main()
