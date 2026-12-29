"""B25 frozen-group continuations and paired stage traces against A02_1000."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_black, alt_order_knots, alt_order_run as run, alt_tone, alt_toning
from . import b02_model, b02_tone, b13_fit, b22_fit, b25_a02, b25_audit, b25_effective, b25_fit
from . import b25_model, b25_replay, b25_saturation_model, chart, chart_fit
from . import control_appearance as app, control_convergence, control_density, control_model
from . import f9_model, full, linear, stages
from .b25_saturation_diagnostics import saturation
from .b25_saturation_fit import GRADES
from .b25_saturation_replay import PROFILE_FIELDS


SPLITS = ("fit", "holdout", "validation")
LIMIT = b25_fit.BUDGET[1]
STAGES = ("linear", "warp", "tone", "regional", "black", "toning", "global", "compression", "warp_exposure")


def groups(d):
    """Partition the 60 physical Grade controls, then add the joint interventions."""
    indices = dict(linear=slice(9), warp=full.WARP, tone=[9, 10, 11, alt_tone.SHADOW, alt_tone.FIT],
                   regional=list(d.regional_indices), black=[alt_black.LEVEL], toning=alt_toning.PAIRS.ravel())
    indices["global"] = [app.CONTRAST, app.PIVOT]
    active = d.mask("xyz")
    masks = {}
    for key, cols in indices.items():
        masks[key] = np.zeros_like(active)
        masks[key][cols] = True
    if active.sum() != 60 or not np.array_equal(sum(masks.values()), active):
        raise ValueError("Groups must partition exactly the open Grade")
    masks["linear_warp"] = masks["linear"] | masks["warp"]
    masks["appearance_toning"] = masks["global"] | masks["regional"] | masks["toning"]
    masks["full"] = active
    return masks


class Restricted:
    """Only zero gradients. Removing controls from the decoder would reset them."""

    def __init__(self, reserve, mask, start):
        self.reserve, self.mask, self.start = reserve, mask, start
        self.per_grade_curvature = reserve.per_grade_curvature

    def compiled(self, z, rows, **kwargs):
        if not np.array_equal(z[~self.mask], self.start[~self.mask]):
            raise ValueError("Step moved a frozen coordinate")
        value, gradient = self.reserve.compiled(z, rows, **kwargs)
        return value, np.where(self.mask, gradient, 0.)


def continue_fit(d, row, training, workers):
    scale = row["normalizer"] * b22_fit.TRAVEL_WEIGHT
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("Invalid travel normalization")
    reserve = b13_fit.grade_reserve(d, "xyz", scale)
    start = np.asarray(row["unit"])
    jobs = [(d, 0, start)]
    kernels = {k: Restricted(reserve, mask, start) for k, mask in groups(d).items()}
    functions = {k: control_convergence.worker(
        training, jobs, "xyz", "scaled", LIMIT, trace=False, model=b25_model.Backend(d), kernels=kernel,
    )[0] for k, kernel in kernels.items()}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {key: pool.submit(fn, 0) for key, fn in functions.items()}
    results = {}
    for key, task in tasks.items():
        r = task.result()
        unit = r["best_unit"]
        cost = reserve.penalty(unit)[0]
        results[key] = dict(unit=unit, objective=r["jax_loss"], penalty=cost,
                            iterations=r["iterations"], stop=r["termination"])
    return results


@partial(jax.jit, static_argnums=(0,))
def trace(d, theta, scene):
    """Follow the actual execution order and split A02 Tone from Follow."""
    a02 = d == b25_a02.DESIGN
    if d.order != ("XTBNSCE" if a02 else "XTFBNSE"):
        raise ValueError("Unexpected stage order")
    knots = alt_order_knots.knots(d.locations)
    prepared = None if a02 else b25_saturation_model.prepare(theta, design=d, knots=knots)
    controls = f9_model.settings(theta, knots, d)
    points = control_model.enter(controls, scene)
    checkpoints = [points]
    for token in d.order:
        if a02:
            if token == "T":
                neutral = controls.at[app.FOLLOW].set(0.)
                checkpoints.append(f9_model.advance(token, neutral, points, knots, d))
            points = f9_model.advance(token, controls, points, knots, d)
        elif token == "T":
            points = b02_tone.apply(controls, points, prepared[0], d.family)
        else:
            points = b02_model.advance(token, controls, points, knots, d, prepared=prepared)
        checkpoints.append(points)
        if token == "S" and not a02:
            # In B25 the open Grade has no built-in compression.
            checkpoints.append(points)
    rgb = stages.output(chart.close(points), controls[control_density.OUTPUT], limit_to_gamut=False)
    return checkpoints, control_model.score_rgb(rgb, "xyz")[1]


def stage_metrics(a, b, mass):
    """Compare the very same source pixels after each prefix of both models."""
    w = mass / mass.sum()
    diff = b - a
    qa, qb = saturation(a), saturation(b)

    def means(points, q):
        return dict(ja=float(w @ points[:, 0]), q=float(w @ q),
                    chroma=float(w @ np.hypot(points[:, 1], points[:, 2])),
                    negative_ja=float(w @ (points[:, 0] < 0.)), below_015=float(w @ (q < .15)))

    return dict(a02=means(a, qa), b25=means(b, qb),
                rms_ja=float(np.sqrt(w @ diff[:, 0]**2)),
                rms_ab=float(np.sqrt(w @ np.sum(diff[:, 1:]**2, axis=1))),
                rms_q=float(np.sqrt(w @ (qb - qa)**2)))


def compare(fits, source, mass):
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    traces, errors = [], {}
    for key, engine in (("a02", f9_model), ("b25", b25_model)):
        d, theta, _ = fits[key]
        points, actual = trace(d, theta, scene)
        expected = engine.render(theta, scene, design=d, mode="xyz")[1]
        if not np.allclose(actual, expected, rtol=1.e-9, atol=1.e-8):
            raise ValueError(f"{key} prefix replay does not reproduce native open output")
        errors[key] = float(np.max(np.abs(actual - expected)))
        traces.append([np.asarray(v) for v in points])
    paired = dict(zip(STAGES, zip(*traces, strict=True), strict=True))
    parts = {"validation": mass > 0.} if source.size == 512 else dict(zip(SPLITS[:2], source.halves()))
    result = {}
    for split, mask in parts.items():
        keep = mask & (mass > 0.)
        result[split] = dict(samples=int(keep.sum()), max_trace_error=errors,
                             stages={k: stage_metrics(a[keep], b[keep], mass[keep]) for k, (a, b) in paired.items()})
    return result


def controls(d, unit, theta):
    physical = b25_model.controls(d, theta, "xyz")
    return b25_audit._controls(d, "xyz", np.asarray(unit), np.asarray(theta), physical)


def physical_changes(d, mask, initial, final):
    changed, free = {}, []
    for i, name in zip(np.flatnonzero(d.mask("xyz")), initial, strict=True):
        before, after = initial[name]["value"], final[name]["value"]
        if mask[i]:
            free.append(name)
        if before != after:
            if not mask[i]:
                raise ValueError(f"Physical control escaped its group: {name}")
            changed[name] = dict(before=before, after=after, delta=after - before)
    return dict(free=free, changed=changed,
                limits={name: info for name, info in final.items() if info["status"] in ("near", "endpoint", "blocked")})


def analyze(args):
    name = args.grade.stem
    index = GRADES.index(name)
    workers = run.pin(index, len(GRADES))
    study = run.read(args.study)
    fits = b25_effective.frozen(study, name)
    d, theta, original = fits["b25"]
    a = b22_fit.inputs(args.chart, args.grade, args.profile, "xyz", "photo", 256)
    if a[3] != study["inputs"][index]:
        raise ValueError("Unexpected B25 training data")
    trials = continue_fit(d, original, chart_fit.training_inputs(*a[:3], "xyz"), workers)
    b = b22_fit.inputs(args.validation_chart, args.validation_grade, args.profile, "xyz", "photo", 512)
    if (b[3] != original["inputs"] or a[3]["chart_sha256"] == b[3]["chart_sha256"]
            or any(a[3][k] != b[3][k] for k in PROFILE_FIELDS)):
        raise ValueError("Unexpected validation data")
    scene = b[0].pixels @ linear.XYZ_D65_TO_AP1.T
    rows = {}
    for key in ("a02", "b25"):
        _, vector, row = fits[key]
        score = b25_a02.errors if key == "a02" else partial(b25_replay.errors, d)
        losses = {k: v for dataset in (a, b) for k, v in score(vector, "xyz", *dataset[:3]).items()}
        if any(not np.isclose(losses[k], row[k], rtol=1.e-7, atol=1.e-9) for k in SPLITS):
            raise ValueError("Frozen winner fails replay")
        rows[key] = dict(unit=row["unit"], **losses)
    initial = controls(d, original["unit"], theta)
    masks = groups(d)
    for key, trial in trials.items():
        vector = b25_replay.settings(d, "xyz", trial["unit"])
        final = controls(d, trial["unit"], vector)
        edits = physical_changes(d, masks[key], initial, final)
        losses = {k: v for dataset in (a, b) for k, v in b25_replay.errors(d, vector, "xyz", *dataset[:3]).items()}
        if not np.isclose(losses["fit"], trial["objective"] - trial["penalty"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Continuation fails training replay")
        roundtrip, _ = b25_audit._roundtrip(d, vector, scene)
        rows[key] = dict(**trial, **edits, **losses, roundtrip=roundtrip)
    for row in rows.values():
        row["against_a02"] = {s: 100. * (row[s] / rows["a02"][s] - 1.) for s in SPLITS}
    paired = compare(fits, a[0], a[2]) | compare(fits, b[0], b[2])
    return dict(grade=name, inputs=a[3], validation_inputs=b[3], design=d.fields(), normalizer=original["normalizer"],
                controls=initial, rows=rows, trace=paired)


def summary(grades):
    lines = ["# B26 open XYZ continuations", "",
             f"Each row starts from the same B25 winner and frees only the named group for up to {LIMIT} more steps. "
             "The original training objective includes its travel penalty. Errors below exclude it. "
             "Percentages use A02_1000 on each split as the sole baseline. "
             "These local continuations measure remaining headroom and cannot identify structural causes alone."]
    for name, record in grades.items():
        lines += ["", "## " + name, "", "| Free controls | Count | Steps | Train MSE | Holdout MSE | 512 MSE | "
                  "Near or blocked | Inverse failures |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, row in record["rows"].items():
            losses = " | ".join(f"{row[s]:.7g} ({row['against_a02'][s]:+.2f}%)" for s in SPLITS)
            counts = f"{len(row['limits'])} | {row['roundtrip']['failures']}" if "free" in row else "— | —"
            lines.append(f"| {key} | {len(row.get('free', []))} | {row.get('iterations', '—')} | {losses} | {counts} |")
        lines += ["", "Paired 512-chart prefixes use identical source pixels and photo weights. "
                  "The Tone row disables A02 Follow. Regional restores Follow or applies B25 regional saturation. "
                  "Only A02 applies compression here. Differences accumulate across stages.", "",
                  "| After | A02 mean q | B25 mean q | RMS Δq | RMS ΔJ_A | RMS Δab |", "|---|---:|---:|---:|---:|---:|"]
        for stage, r in record["trace"]["validation"]["stages"].items():
            lines.append(f"| {stage} | {r['a02']['q']:.5f} | {r['b25']['q']:.5f} | {r['rms_q']:.5f} | "
                         f"{r['rms_ja']:.5g} | {r['rms_ab']:.5g} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=Path, action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    for key in ("study", "chart", "grade", "profile", "validation-chart", "validation-grade"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.row:
        records = [run.read(path) for path in args.row]
        if tuple(r["grade"] for r in records) != GRADES or records[0]["design"] != records[1]["design"]:
            raise ValueError("Expected matched open grades")
        grades = {r["grade"]: r for r in records}
        run.save(args.output_dir, dict(baseline=b25_a02.LABEL, steps=LIMIT, grades=grades))
        (args.output_dir / "summary.md").write_text(summary(grades))
    else:
        run.save(args.output_dir, analyze(args))


if __name__ == "__main__":
    main()
