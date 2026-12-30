"""Matched replay of continuous layouts, including materialized AP1 round trips."""
import argparse
from functools import partial
import os
from pathlib import Path
import warnings

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, linear, ok_model, ok_train, pg01_model


SPACES = ("cam", "oklch")
SPLITS = ("holdout", "validation")
_THRESHOLDS = (1.e-4, 1.e-3, 1.e-2)


@partial(jax.jit, static_argnames=("design", "display", "inverse"))
def _grade(theta, scene, *, design, display=False, inverse=False):
    return ok_model.grade(theta, scene, design=design, display=display, inverse=inverse)


def compile_single(d, count):
    """Trace all three 32-bit kernels together without cached 64-bit index constants."""
    source = np.empty((count, 3), np.float32)
    params = np.empty_like(d.reset, dtype=np.float32)
    # In-memory studies may already have traced these same operations in float64.
    jax.clear_caches()
    with jax.enable_x64(False), warnings.catch_warnings():
        # Shared Grade kernels request float64 explicitly. JAX lowers these to float32 here.
        warnings.filterwarnings("ignore", message=".*float64.*truncated to dtype float32.*", category=UserWarning)
        return tuple(_grade.lower(params, source, design=d, **kwargs).compile()
                     for kwargs in ({}, dict(inverse=True), dict(display=True)))


def _roundtrip(kernels, params, source, display):
    """Materialize intermediate open AP1. Only the forward score uses optional Output."""
    forward, inverse, output = kernels
    opened = np.asarray(forward(params, source))
    restored = np.asarray(inverse(params, opened))
    final = np.asarray(output(params, source)) if display else opened
    for rgb in (opened, restored, final):
        if rgb.dtype != source.dtype or not np.isfinite(rgb).all():
            raise ValueError(f"Expected finite {source.dtype} values from replay kernels")
    residual = np.abs(restored.astype(float) - source) / (1. + np.abs(source.astype(float)))
    error = residual.max(axis=1)
    i = int(error.argmax())
    return final.astype(float, copy=False), error, dict(index=i, source=source[i].tolist(),
                                                        opened=opened[i].tolist(), recovered=restored[i].tolist())


def single_precision(kernels, theta, scene, display):
    """Round controls and AP1 inputs once, before applying the open Grade."""
    return _roundtrip(kernels, theta.astype(np.float32), scene.astype(np.float32), display)


def double_precision(d, theta, scene, display):
    kernels = tuple(partial(_grade, design=d, **options) for options in ({}, dict(inverse=True), dict(display=True)))
    return _roundtrip(kernels, np.asarray(theta, dtype=float), np.asarray(scene, dtype=float), display)


@partial(jax.jit, static_argnames=("mode",))
def _features(rgb, mode):
    return ok_train.features(ok_train.viewed(rgb, mode))


def pixel_losses(output, mode, target_features, mse):
    diff = np.asarray(_features(output, mode)) - target_features
    scores = (np.sum(diff.reshape(-1, 3, 3)**2, axis=-1) / mse).mean(axis=-1)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite target error")
    return scores


def _statistics(error, weights, thresholds):
    """Report zero-mass probes in the counts but leave unsupported photo statistics absent."""
    supported = weights > 0.
    p99 = p999 = largest = None
    if supported.any():
        order = np.argsort(error)
        cdf = np.cumsum(weights[order])
        p99, p999 = map(float, error[order[np.searchsorted(cdf, cdf[-1] * np.array([.99, .999]))]])
        largest = float(error[supported].max())
    above = {}
    for t in thresholds:
        mask = error > t
        fraction = float(np.average(mask, weights=weights)) if largest is not None else None
        above[f"{t:g}"] = dict(count=int(mask.sum()), photo_fraction=fraction)
    return dict(samples=len(error), maximum=float(error.max()) if len(error) else None, photo_p99=p99,
                photo_p999=p999, supported_max=largest, thresholds=above)


def precision_stats(error, weights, negative, *, breakdown=False, double=False):
    """Sign-specific photo fractions condition on the group. Its weight is the share of all mass."""
    thresholds = (2.e-8, *_THRESHOLDS) if double else _THRESHOLDS
    result = _statistics(error, weights, thresholds)
    result["nonnegative_max"] = float(error[~negative].max()) if not negative.all() else None
    if breakdown:
        for key, mask in (("signed", negative), ("nonnegative", ~negative)):
            result[key] = _statistics(error[mask], weights[mask], thresholds)
            result[key]["weight"] = float(weights[mask].sum() / weights.sum())
    return result


def partition(scores, weights, mask):
    """Each group's contribution includes its original share of photographic weight."""
    return dict(weight=float(weights[mask].sum()), **{
        space: float(np.dot(weights[mask], values[mask])) for space, values in scores.items()})


def compare_pixels(chart, scene, mass, scores, single, split, *, reference="cam"):
    mask = chart.holdout if split == "holdout" else np.ones(len(scene), bool)
    w = np.where(mask, mass, 0.)
    w /= w.sum()
    negative = np.any(scene < 0., axis=1)
    parts = {k: partition(scores, w, chart.region == i) for i, k in enumerate(chart.regions)}
    wins = {s + "_win_weight": float(w[v < scores[reference]].sum())
            for s, v in scores.items() if reference is not None and s != reference}
    return dict(double=partition(scores, w, mask), single=partition(single, w, mask),
                signed=partition(scores, w, negative), nonnegative=partition(scores, w, ~negative),
                below_minus_1e_5=partition(scores, w, np.any(scene < -1.e-5, axis=1)),
                regions=parts, **wins)


def aggregate(grades, split, spaces=SPACES):
    """Keep the original group weights when splitting scores by sign."""
    groups = {"balanced": grades, "Open XYZ": [r for r in grades if r["mode"] == "xyz"],
              "Display": [r for r in grades if r["mode"] == "aces"], "Equal grades": grades}
    result = {}
    for label, rows in groups.items():
        weights = [(.25 if r["mode"] == "xyz" else 1. / 14.) if label == "balanced"
                   else 1. / len(rows) for r in rows]
        result[label] = {
            part: {s: sum(w * r[split][part][s] for w, r in zip(weights, rows, strict=True))
                   for s in ("weight", *spaces)}
            for part in ("double", "single", "signed", "nonnegative", "below_minus_1e_5")
        }
    return result


def _matched(args, report, spaces, steps):
    inputs = report["inputs"]
    if (len(args.grades) != 9 or len(inputs) != 9 or
            {p.stem for p, _ in args.grades} != inputs.keys() or
            any(p.stem != q.stem for p, q in args.grades) or
            sorted(i["training"]["mode"] for i in inputs.values()) != ["aces"] * 7 + ["xyz"] * 2):
        raise ValueError("Expected the nine matched refit grades")
    models = {}
    fits = {}
    for s in spaces:
        selected = [m for m in report["models"] if m["id"] == s + "-refit"]
        if len(selected) != 1 or selected[0]["space"] != s:
            raise ValueError(f"Expected one continuous layout for {s}")
        models[s] = selected[0]
        rows = [f for f in models[s]["fits"] if f["steps"] == steps]
        fits[s] = {f["grade"]: f for f in rows}
        if (len(rows) != 9 or fits[s].keys() != inputs.keys() or
                any(r["mode"] != inputs[r["grade"]]["training"]["mode"] for r in rows)):
            raise ValueError(f"Unmatched {steps}-step looks for {s}")
    return models, fits


def _check_inputs(samples, origin):
    """Recompute the common metric scales using only the photographic training half."""
    chart, target, mass = samples[0]
    primary, external = origin["training"], origin["validation"]
    if (primary["chart_sha256"] == external["chart_sha256"] or
            primary["corpus_sha256"] != external["corpus_sha256"]):
        raise ValueError("Expected an independent chart with the same photographic corpus")
    keep = ~chart.holdout & (mass > 0.)
    rgb = chart.pixels[keep] @ linear.XYZ_D65_TO_AP1.T
    reference = ok_train.viewed(jax.device_put(rgb), primary["mode"])
    mse = ok_train.normalization(reference, target[keep], mass[keep])
    if np.shape(origin["mse"]) != (len(ok_train.METRICS),) or not np.allclose(
            origin["mse"], mse, rtol=1.e-10, atol=0.):
        raise ValueError("Changed photographic metric normalization")


def _replay(args, report, spaces, steps, *, detailed):
    models, fits = _matched(args, report, spaces, steps)
    return replay_models(args, report["inputs"], models, fits, detailed=detailed, reference="cam")


def replay_models(args, inputs, models, fits, *, detailed, reference=None, designs=None, parameters=ok_model.parameters):
    """Replay named layouts. Multiple IDs can use the same underlying working space."""
    spaces = tuple(models)
    if designs is None:
        designs = {s: ok_model.design(m["space"], m["layout"]) for s, m in models.items()}
    precisions = ("inverse", "inverse64") if detailed else ("inverse",)
    errors = {precision: {s: [] for s in spaces} for precision in precisions}
    weights, negative, grades = [], [], {}
    kernels = {s: compile_single(d, 256**2 + 512**2) for s, d in designs.items()}
    # Keep compiled executables, but isolate 64-bit tracing from the single-precision constants.
    jax.clear_caches()
    for primary, external in args.grades:
        name = primary.stem
        origin = inputs[name]
        mode = origin["training"]["mode"]
        row = dict(mode=mode, **{key: {} for key in precisions})
        samples = []
        for source, path, size, key in ((args.chart, primary, 256, "training"),
                                        (args.validation, external, 512, "validation")):
            chart, target, mass, actual = b22_fit.inputs(source, path, args.profile, mode, "photo", size)
            if actual != origin[key]:
                raise ValueError("Changed chart, look, or photographic weights")
            samples.append((chart, target, mass))
        if detailed:
            _check_inputs(samples, origin)
        scene = np.concatenate([c.pixels for c, _, _ in samples]) @ linear.XYZ_D65_TO_AP1.T
        target = np.asarray(ok_train.features(np.concatenate([t for _, t, _ in samples])))
        w = np.concatenate([m for _, _, m in samples])
        weights.append(w / w.sum() * (.25 if mode == "xyz" else 1. / 14.))
        neg = np.any(scene < 0., axis=1)
        negative.append(neg)
        scores, single = {}, {}
        for s, d in designs.items():
            theta = parameters(d, fits[s][name]["controls"])
            if not detailed:
                rgb = _grade(theta, scene, design=d, display=mode == "aces")
                scores[s] = pixel_losses(rgb, mode, target, origin["mse"])
            for precision in precisions:
                double = precision == "inverse64"
                rgb, error, worst = (double_precision(d, theta, scene, mode == "aces") if double else
                                     single_precision(kernels[s], theta, scene, mode == "aces"))
                worst["weight"] = float(w[worst["index"]] / w.sum())
                losses = scores if double else single
                losses[s] = pixel_losses(rgb, mode, target, origin["mse"])
                errors[precision][s].append(error)
                stats = precision_stats(error, w, neg, breakdown=detailed, double=double)
                row[precision][s] = dict(stats, worst=worst)
        start = 0
        for split, (chart, _, mass) in zip(SPLITS, samples, strict=True):
            section = slice(start, start + len(mass))
            parts = compare_pixels(chart, scene[section], mass, {s: v[section] for s, v in scores.items()},
                                   {s: v[section] for s, v in single.items()}, split, reference=reference)
            for s in spaces:
                if not np.isclose(parts["double"][s], fits[s][name]["losses"][split]["mix"], rtol=1.e-6, atol=1.e-9):
                    raise ValueError(f"Replay mismatch for {s} / {name} / {split}")
            row[split] = parts
            start += len(mass)
        grades[name] = row
    w, neg = np.concatenate(weights), np.concatenate(negative)
    stats = {key: {s: precision_stats(np.concatenate(rows), w, neg, breakdown=detailed,
                                      double=key == "inverse64") for s, rows in items.items()}
             for key, items in errors.items()}
    totals = {split: aggregate(list(grades.values()), split, spaces) for split in SPLITS}
    return dict(grades=grades, totals=totals, layouts={s: m["landmarks"] for s, m in models.items()}, **stats)


def replay(args):
    report = run.read(args.report)
    if report["format"] != ok_train.FORMAT:
        raise ValueError("Expected the original Oklch study")
    return _replay(args, report, SPACES, 100, detailed=False)


def replay_refits(args, report):
    """Replay all three continuous 250-step models without reading a separate report file."""
    if (report["format"] != ok_train.REFITS or tuple(report["metrics"]) != ok_train.METRICS
            or report["view"] != pg01_model.VIEW):
        raise ValueError("Mismatched refit format, scoring coordinates or display transform")
    return _replay(args, report, ok_train.REFIT_SPACES, ok_train.REFIT_STEPS, detailed=True)


def _cells(values):
    a, b = (values[s] for s in SPACES)
    change = f"{b / a - 1.:+.2%}" if a else "—"
    return f"{a:.7f} | {b:.7f} | {change}"


def markdown(data):
    yield "# PG 0.1 and PG 0.1 Oklch with continuous landmarks"
    yield ""
    yield ("The 100-step settings are frozen. Each model has its own 14 unrounded landmarks. "
           "Lower is better. Changes are relative to PG 0.1. Open XYZ and display grades each "
           "supply half the balanced score. The display view is OpenDRT v1.1.0 Standard. "
           "Both charts measure the same nine looks.")
    yield ""
    yield "| Photographic error | PG holdout | Oklch holdout | Change | PG validation | Oklch validation | Change |"
    yield "|---|" + "---:|" * 6
    for label in data["totals"]["holdout"]:
        values = [_cells(data["totals"][split][label]["double"]) for split in SPLITS]
        yield f'| {label} | {" | ".join(values)} |'
    for name, row in data["grades"].items():
        values = [_cells(row[split]["double"]) for split in SPLITS]
        yield f'| {name} | {" | ".join(values)} |'
    yield ""
    yield "## Which source colors account for the difference?"
    yield ""
    yield ("The negative group includes inputs with any AP1 channel below zero. "
           "Both contributions retain their original photographic weights and sum to the balanced score. "
           "The last row of each split checks how much of the negative contribution persists away from zero.")
    yield ""
    yield "| Split | Minimum AP1 channel | Weight | PG contribution | Oklch contribution | Change |"
    yield "|---|---|---:|---:|---:|---:|"
    for split in SPLITS:
        for key, label in (("nonnegative", "≥ 0"), ("signed", "< 0"), ("below_minus_1e_5", "Subset below −0.00001")):
            p = data["totals"][split]["balanced"][key]
            yield f'| {split} | {label} | {p["weight"]:.4%} | {_cells(p)} |'
    yield ""
    yield "## Float32 replay"
    yield ""
    yield ("JAX ran both Grades in single precision on CPU. The forward fit includes Output on display grades. "
           "OpenDRT and error measurement stayed in float64. These numbers characterize the fitter kernels. "
           "Product shaders and host precision may differ.")
    yield ""
    yield "| Split | Precision | PG | Oklch | Change |"
    yield "|---|---|---:|---:|---:|"
    for split in SPLITS:
        for k, bits in (("single", 32), ("double", 64)):
            yield f'| {split} | {bits} | {_cells(data["totals"][split]["balanced"][k])} |'
    yield ""
    yield ("For inversion we materialize the open AP1 Grade before applying its inverse. Each probe "
           "uses the largest absolute channel difference divided by one plus the absolute source channel. "
           "The two full charts have equal weight for photographic quantiles, including training colors. "
           "The threshold counts include every chart color, even those with no photographic weight.")
    yield ""
    yield "| Float32 round trip | PG | Oklch |"
    yield "|---|---:|---:|"
    stats = [data["inverse"][s] for s in SPACES]
    for k, label in (("samples", "Total probes"), ("photo_p99", "Photo p99"), ("photo_p999", "Photo p99.9"),
                     ("nonnegative_max", "Worst nonnegative AP1"), ("maximum", "Worst overall")):
        values = [f"{r[k]:,}" if k == "samples" else f"{r[k]:.6g}" for r in stats]
        yield f'| {label} | {" | ".join(values)} |'
    for threshold in stats[0]["thresholds"]:
        counts = [r["thresholds"][threshold] for r in stats]
        values = [f'{r["count"]:,} ({r["photo_fraction"]:.8%})' for r in counts]
        yield f'| Above {threshold} (photo weight) | {" | ".join(values)} |'
    yield ""
    yield "## Continuous positions"
    yield ""
    yield ("Lightness positions are neutral-equivalent nits. The saturation pivot is the raw "
           "chroma-to-lightness ratio in each calibrated grading space.")
    yield ""
    yield "| Landmark | PG | Oklch |"
    yield "|---|---:|---:|"
    for name in data["layouts"]["cam"]:
        positions = [data["layouts"][s][name] for s in SPACES]
        values = [f'{p["native"] if p["nits"] is None else p["nits"]:.7g}' for p in positions]
        yield f'| {name} | {" | ".join(values)} |'
    yield ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "validation", "profile", "report", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grades", type=Path, nargs=2, action="append", required=True)
    args = parser.parse_args()
    run.pin(0, 1)
    data = replay(args)
    run.save(args.output_dir, data, "pair.json")
    (args.output_dir / "comparison.md").write_text("\n".join(markdown(data)), encoding="utf-8")


if __name__ == "__main__":
    main()
