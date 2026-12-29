"""Replay and compare three slope placements with an adjustable first input."""
import argparse
from collections import Counter
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, alt_tone, b02_tone, b13_model
from . import b13_report as replay, b14_report as prior, b15_fit, b15_model, f9_model
from .b14_report import ARMS, BASE, EV_TOLERANCE, NEIGHBORS, SAMPLES
from .b14_report import _change, _control_label, _distribution, _key, _number, _overlap


TOE, FIXED, LOW, MATCHED = ("B15-" + family for family in b15_model.FAMILIES)
LABELS = {BASE: "T12", TOE: "T15", FIXED: "T16", LOW: "T17", MATCHED: "T17 at T15 landmarks"}
WATCH = (*prior.WATCH, "input_low_midtones_ev")
COMMON_START = 1


def _unexplained(matrix):
    """Fraction of first-column energy remaining after fitting all four other derivatives."""
    target = matrix[:, 0]
    energy = target @ target
    if not energy:
        return None
    others = matrix[:, 1:]
    residual = target - others @ np.linalg.lstsq(others, target, rcond=None)[0]
    return float(np.clip((residual @ residual) / energy, 0., 1.))


def _bend(curve):
    """Probe each interval up to Midtones, including both sides of every interior join."""
    source = curve[0][:-2]
    # Both axes have unit distance from Black to White. Stop just inside
    # the upper edge because searchsorted selects the next interval there.
    t = jnp.linspace(0., 1. - 1.e-9, 513)
    x = (source[:-1, None] + jnp.diff(source)[:, None] * t).ravel()
    derivative = jax.grad(lambda h: b02_tone.remap(h, curve, 12))
    slope, change = jax.jvp(jax.vmap(derivative), (x,), (jnp.ones_like(x),))
    curvature = 100. * jnp.abs(change) / (1. + slope**2)**1.5
    return curvature.max(), x[jnp.argmax(curvature)], slope.min(), slope.max()


def _responses(design, rows):
    """Probe neutral Tone and Black Level at reset and at each fitted set of physical controls."""
    baseline = design.key == BASE
    slope = replay.name(design, alt_tone.SHADOW)
    first = replay.name(design, 9)
    names = (slope, *NEIGHBORS, first, "input_highlights_ev")
    values = [[row["grade_controls"][name] for name in names] for row in rows]
    target = alt_order_knots.knots(design.locations)[0]
    reset = jnp.asarray(design.reset)
    h = jnp.linspace(0., 100., SAMPLES)

    def brightness(v):
        theta = reset.at[alt_tone.SHADOW].set(v[0]).at[alt_tone.FIT].set(v[1])
        theta = theta.at[9:12].set(reset[9:12] * jnp.exp2(jnp.stack((v[4], v[2], v[5]))))
        if baseline:
            curve = b13_model.prepare(theta, target, design.variant)
            toned = b02_tone.remap(h, curve, 12)
        else:
            curve = b15_model.prepare(theta, target, design.variant, design.shadow_j)
            toned = b15_model.remap(h, curve)
        light = f9_model.black_j(design, toned, v[3], design.locations[6], design.locations[9])
        return light, (curve[0], jnp.stack(_bend(curve)))

    probes = jnp.asarray([[0.] * len(names), *values])
    jacobian, (sources, bends) = jax.jit(jax.vmap(jax.jacfwd(brightness, has_aux=True)))(probes)
    if (not np.isfinite(jacobian).all() or not np.all(np.diff(sources) > 0.)
            or not np.isfinite(bends).all() or not np.all(bends[:, 2] > 0.)):
        raise ValueError(f"Invalid source order or brightness response in {design.key}")
    for matrix, source, bend in zip(np.asarray(jacobian), np.asarray(sources), np.asarray(bends), strict=True):
        response = _overlap(names[:5], matrix[:, :5])
        permuted = matrix[:, [4, 1, 2, 3, 0]]
        low = _overlap((first, *NEIGHBORS, slope), permuted)
        # T16 has a fixed Shadows source just before the adjustable first input.
        widths = np.diff(source)
        yield dict(**response, low_input=first, low_signed_cosine=low["signed_cosine"],
                   low_joint_share=low["joint_share"], source_j=source.tolist(),
                   peak_curvature=float(bend[0]), peak_source_j=float(bend[1]),
                   minimum_slope=float(bend[2]), maximum_slope=float(bend[3]),
                   residual_share=_unexplained(matrix[:, :5]), low_residual_share=_unexplained(permuted),
                   first_width_j=float(widths[-4]), mid_width_j=float(widths[-3]))


def _diagnostics(model):
    if model["code"] == BASE:
        design = b13_model.Design(**model["design"], variant=model["variant"],
                                  shared_nits=tuple(map(tuple, model["shared_nits"])))
    else:
        design = b15_model.Design(**model["design"], variant=model["variant"], shadow_j=model["shadow_j"])
    low, high = design.ev_limits
    model["ev_limits"] = {replay.name(design, i + 9): [float(low[i]), float(high[i])] for i in range(3)}
    pairs = [r for arm in ARMS for r in model[arm]["pairs"]]
    reset, *fitted = _responses(design, pairs)
    model["reset_response"] = reset
    for row, response in zip(pairs, fitted, strict=True):
        row["response"] = response
    for arm in ARMS:
        rows = model[arm]["pairs"]
        summary = model[arm]["summary"]
        for field in ("joint_share", "low_joint_share", "residual_share", "low_residual_share",
                      "first_width_j", "mid_width_j", "peak_curvature", "minimum_slope", "maximum_slope"):
            summary[field] = _distribution(r["response"][field] for r in rows)
        for prefix, key, rms in (("", "slope", "slope_rms"), ("low_", "low_input", "low_rms")):
            summary[rms] = _distribution(r["response"]["rms"][reset[key]] for r in rows)
            signed = prefix + "signed_cosine"
            summary[prefix + "absolute_cosine"] = {
                k: _distribution(abs(v) if v is not None else None for v in
                                 (r["response"][signed][k] for r in rows))
                for k in reset[signed]
            }
        summary["control_travel"] = {
            k: dict(values=_distribution(r["grade_controls"][k] for r in rows),
                    closest_end=_distribution(min(r["travel"][k]["room"]) for r in rows),
                    status=dict(Counter(r["travel"][k]["status"] for r in rows)))
            for k in WATCH if k in rows[0]["grade_controls"]
        }


def _compare(rows, reference):
    """Extend the paired M/H start audit to the first input, including the T12 Shadows offset."""
    comparison = prior._compare(rows, reference)
    by_key = {_key(r): r for r in reference}
    for row, delta in zip(rows, comparison["pairs"], strict=True):
        ref = by_key[_key(row)]
        current = {r["start"]: r["initial_low_ev"] for r in row["starts"]}
        previous = {r["start"]: r["initial_low_ev"] for r in ref["starts"]}
        for start in delta["starts"]:
            i = start["start"]
            start["delta_ev"].insert(0, current[i] - previous[i])
    deltas = np.abs([s["delta_ev"] for c in comparison["pairs"] for s in c["starts"]])
    initial = comparison["initial_ev"]
    initial["order"].insert(0, rows[0]["response"]["low_input"])
    initial["reference_first"] = reference[0]["response"]["low_input"]
    initial["different"] = int(np.any(deltas > EV_TOLERANCE, axis=1).sum())
    initial["max_absolute_delta"] = deltas.max(axis=0).tolist()
    return comparison


def collect(baseline, rows, historical):
    models = {r["code"]: r for r in (baseline, *rows)}
    if (len(rows) != 4 or set(models) != set(LABELS) or baseline["code"] != BASE
            or tuple(baseline["budget"]) != b15_fit.BUDGET
            or any(models[TOE][k] != models[MATCHED][k] for k in ("tone_j", "nits", "design"))):
        raise ValueError("Expected T12, T15, T16, T17 and T17 at the T15 landmarks")
    models = {code: models[code] for code in LABELS}
    if any(historical[k] != baseline[k] for k in
           ("code", "chart", "validation_chart", "validation_grades", "budget", "design", "shared_nits")):
        raise ValueError("Mismatched historical T12 reference")
    for code, model in models.items():
        if (model["variant"] != code.split("-", 1)[1]
                or any(model[k] != baseline[k] for k in
                       ("chart", "validation_chart", "validation_grades", "budget"))):
            raise ValueError(f"Unmatched source, validation data or budget in {code}")
        for arm in ARMS:
            pairs = model[arm]["pairs"]
            expected = {_key(r) for r in baseline["free"]["pairs"] if arm == "free" or r["mode"] == "aces"}
            if (len(expected) != (18 if arm == "free" else 14) or len(pairs) != len(expected)
                    or {_key(r) for r in pairs} != expected):
                raise ValueError(f"Unmatched grade, mode or weighting in {code} {arm}")
            for pair in pairs:
                start, = [r for r in pair["starts"] if r["start"] == COMMON_START]
                if np.max(np.abs([start["initial_low_ev"], *start["initial_ev"]])) > EV_TOLERANCE:
                    raise ValueError(f"Expected neutral Tone inputs in start {COMMON_START}")
        _diagnostics(model)
        model["fixed"]["vs_free"] = _compare(model["fixed"]["pairs"], model["free"]["pairs"])
    for arm in ARMS:
        for code, model in models.items():
            model[arm]["vs_historical"] = replay._compare(model[arm]["pairs"], historical[arm]["pairs"])
            if code != BASE:
                model[arm]["vs_t12"] = _compare(model[arm]["pairs"], baseline[arm]["pairs"])
                if model[arm]["vs_t12"]["initial_ev"]["different"]:
                    raise ValueError(f"Unpaired Tone input offsets for {code} {arm}")
                model[arm]["common_vs_t12"] = replay._compare(model[arm]["common"], baseline[arm]["common"])
            if code not in (BASE, TOE):
                model[arm]["vs_t15"] = _compare(model[arm]["pairs"], models[TOE][arm]["pairs"])
        models[LOW][arm]["vs_matched"] = _compare(models[LOW][arm]["pairs"], models[MATCHED][arm]["pairs"])
    return dict(models=models, common_start=COMMON_START, chart=baseline["chart"],
                validation_chart=baseline["validation_chart"],
                budget=baseline["budget"], penalty=b15_fit.WEIGHT,
                response_probe=dict(samples=SAMPLES, uniform_input_j=[0., 100.], stages=["Tone", "Black Level"],
                                    metric="Cosine between output derivatives for physical controls",
                                    joint_share="Fraction of response energy projected onto the three neighbors",
                                    neighbors=list(NEIGHBORS)))


def _placements(models):
    yield "## Anchor placement"
    yield ""
    yield ("Each cell gives Jₐ followed by nits. The first adjustable input is Shadows on T12 "
           "and Low Midtones on the other curves. T16 fits one extra Shadows landmark. Its source "
           "and destination stay equal for every grade.")
    yield ""
    yield "| Curve | Slope at | Fixed Shadows | First | Midtones | Highlights | Placement | Boundaries |"
    yield "|---|---|---:|---:|---:|---:|---|---|"
    for code, label in LABELS.items():
        model = models[code]
        placement = model["placement"]
        steps = "Inherited" if not placement else str(placement["iterations"]) + " iterations"
        if placement and not placement["converged"]:
            steps += " (unconverged)"
        limits = ", ".join(placement["boundaries"]) if placement else ""
        positions = [f"{j:.6f} / {n:.6f}" for j, n in zip(model["tone_j"], model["nits"], strict=True)]
        extra = f'{model["shadow_j"]:.6f} / {model["shadow_nits"]:.6f}' if code == FIXED else "—"
        where = {BASE: "Shadows", TOE: "Black", FIXED: "Shadows"}.get(code, "Low Midtones")
        yield f'| {label} | {where} | {extra} | ' + " | ".join(positions) + f' | {steps} | {limits or "—"} |'
    yield ""
    yield ("EV ranges are relative to each destination before conditioning adjacent inputs on each other. "
           "The start audit compares the same optimizer starts against T12 across both Transition settings. "
           "It counts changes above 10⁻¹⁰ EV in any input. Equal offsets can correspond to different absolute sources.")
    yield ""
    yield "| Curve | First EV | Midtones EV | Highlights EV | Changed starts | Max absolute Δ EV, first / mid / high |"
    yield "|---|---:|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        model = models[code]
        ranges = []
        for key in (model["reset_response"]["low_input"], "input_midtones_ev", "input_highlights_ev"):
            low, high = model["ev_limits"][key]
            ranges.append(f"{low:+.4f} to {high:+.4f}")
        changed = maximum = "—"
        if code != BASE:
            starts = [model[arm]["vs_t12"]["initial_ev"] for arm in ARMS]
            changed = f'{sum(v["different"] for v in starts)} / {sum(v["count"] for v in starts)}'
            maximum = " / ".join(f"{v:.3g}" for v in np.max([s["max_absolute_delta"] for s in starts], axis=0))
        yield f'| {label} | ' + " | ".join(ranges) + f' | {changed} | {maximum} |'


def _losses(models, budget):
    yield "## Paired loss changes"
    yield ""
    yield (f"Each fit used {budget[0]} starts of up to {budget[1]} iterations. Free Transition includes "
           "nine grades with photo and uniform weighting. Fixed Transition refits the seven ACES grades "
           "with Transition set to one. Percentages average the within-pair loss changes. Negative values "
           "indicate improvement. The independent chart is 512². Exposure changes are in EV.")
    yield ""
    yield ("The two T17 comparisons at T15 landmarks separate the effect of moving the slope from "
           "the effect of refitting destinations. T12 uses the B13 shared EV range. B15 uses physical "
           "nit limits, with a higher first input floor for T16.")
    yield ""
    yield ("| Comparison | Fits | Train | Holdout | Independent | Wins holdout / independent | "
           "Δ Exposure | Absolute Δ |")
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for arm in ARMS:
        for code in (TOE, FIXED, LOW, MATCHED):
            yield _change(f"{LABELS[code]} vs T12, {arm}", models[code][arm]["vs_t12"])
        for code in (FIXED, LOW, MATCHED):
            yield _change(f"{LABELS[code]} vs T15, {arm}", models[code][arm]["vs_t15"])
        yield _change(f"T17 vs T17 at T15 landmarks, {arm}", models[LOW][arm]["vs_matched"])
    for code, label in LABELS.items():
        yield _change(f"{label}, fixed vs free", models[code]["fixed"]["vs_free"])
    yield ""
    yield "### Sensitivity to the starting edit"
    yield ""
    yield ("Both starting edits use zero EV for the first input. The first carries over the original "
           "Midtones and Highlights edits, the second uses zero EV for all three inputs. "
           "The main comparison uses the better training objective. The rightmost columns "
           "score only the run with neutral inputs for both the candidate and T12.")
    yield ""
    yield "| Curve vs T12 | Photo | Uniform | Both starts | Neutral start holdout | Neutral start independent |"
    yield "|---|---:|---:|---:|---:|---:|"
    for arm in ARMS:
        for code in (TOE, FIXED, LOW, MATCHED):
            row = models[code][arm]
            best, neutral = row["vs_t12"], row["common_vs_t12"]
            yield (f'| {LABELS[code]}, {arm} | {best["photo"]["holdout"]:+.3f}% | '
                   f'{best["uniform"]["holdout"]:+.3f}% | {best["holdout"]:+.3f}% | '
                   f'{neutral["holdout"]:+.3f}% | {neutral["validation"]:+.3f}% |')
    yield ""
    yield "### Comparison with the original B13-T12 results"
    yield ""
    yield ("The original T12 starts included large Input Shadows offsets that would clip in several "
           "Low Midtones designs. This table keeps the original T12 results as a separate reference.")
    yield ""
    yield "| Curve vs original T12 | Holdout | Independent | Holdout wins |"
    yield "|---|---:|---:|---:|"
    for arm in ARMS:
        for code, label in LABELS.items():
            c = models[code][arm]["vs_historical"]
            yield (f'| {label}, {arm} | {c["holdout"]:+.3f}% | {c["validation"]:+.3f}% | '
                   f'{c["wins"]}/{c["count"]} |')


def _travel(models):
    yield "## Control travel and reconstruction"
    yield ""
    yield ("Room measures travel to the closer end as a fraction of the full range while holding "
           "the other controls fixed. Near means within 5% of an end, with endpoints within 10⁻⁶. "
           "Default endpoints and inactive controls are counted separately in the JSON. Widths are "
           "the narrowest fitted intervals in Jₐ to either side of the first adjustable source. "
           "The inverse check covers the open Grade on the 256² chart, using the greater of "
           "0.00003 and 0.0001 times the peak absolute input channel as its tolerance.")
    yield ""
    yield ("| Curve | Mean Exposure | Min Exposure room | Min first room | Min widths before / after | "
           "Endpoints | Near | Inverse failures | Max error / tolerance |")
    yield "|---|---:|---:|---:|---:|---|---|---:|---:|"
    hits = []
    for code, label in LABELS.items():
        model = models[code]
        for arm in ARMS:
            result = model[arm]
            summary = result["summary"]
            controls = summary["control_travel"]
            exposure = controls["exposure"]
            first = controls[model["reset_response"]["low_input"]]
            counts = [", ".join(f"{_control_label(k)} × {v}" for k, v in sorted(summary[field].items())) or "None"
                      for field in ("endpoints", "near")]
            yield (f'| {label}, {arm} | {exposure["values"]["mean"]:+.3f} | {exposure["closest_end"]["minimum"]:.2%} | '
                   f'{first["closest_end"]["minimum"]:.2%} | {summary["first_width_j"]["minimum"]:.4f} / '
                   f'{summary["mid_width_j"]["minimum"]:.4f} | {counts[0]} | {counts[1]} | '
                   f'{summary["roundtrip_failures"]} | {summary["roundtrip_max_ratio"]:.3g} |')
            changes = {_key(p): p["holdout"] for p in result.get("vs_t12", {}).get("pairs", [])}
            for row in result["pairs"]:
                for key in WATCH:
                    info = row["travel"].get(key)
                    if info and info["status"] in ("endpoint", "near"):
                        down, up = info["room"]
                        side = "low" if down < up else "high"
                        shift = "—" if code == BASE else f"{changes[_key(row)]:+.3f}%"
                        hits.append(f'| {label}, {arm} | {row["grade"]} | {row["weight"]} | {_control_label(key)} | '
                                    f'{row["grade_controls"][key]:.5f} | {info["status"]}, {side} | '
                                    f'{min(down, up):.4%} | {shift} |')
    yield ""
    if hits:
        yield "### Tone and Exposure settings within 5% of a non-default endpoint"
        yield ""
        yield "| Curve | Grade | Weight | Control | Value | Status | Room | Δ holdout vs T12 |"
        yield "|---|---|---|---|---:|---|---:|---:|"
        yield from hits
    else:
        yield "No Tone or Exposure setting reached the 5% zone of a non-default endpoint."


def _overlaps(models):
    yield "## Brightness response"
    yield ""
    yield (f"Differentiate Tone followed by Black Level at {SAMPLES:,} neutral inputs uniformly spaced "
           "from Jₐ 0 to 100. RMS gives sensitivity in Jₐ per stop. The next four columns give absolute "
           "cosines between derivatives. Paired control means the first input for the slope row and the "
           "slope for the first input row. A cosine of one means parallel or opposite responses.")
    yield ""
    yield ("Joint share measures the fraction of derivative energy explained by Midtone Contrast, Input "
           "Midtones and Black Level together. Remaining measures the fraction left after also fitting "
           "the paired control. Smaller remaining values indicate more redundancy on this neutral ramp. "
           "Fitted rows show means. A dash indicates a zero response with undefined overlap.")
    yield ""
    yield ("| Curve | Control | RMS | Midtone Contrast | Input Midtones | Black Level | Paired control | "
           "Joint share | Remaining |")
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        model = models[code]
        reset = model["reset_response"]
        for prefix, key, other, rms in (("", "slope", "low_input", "slope_rms"),
                                        ("low_", "low_input", "slope", "low_rms")):
            control = _control_label(reset[key])
            targets = (*NEIGHBORS, reset[other])
            fields = (prefix + "joint_share", prefix + "residual_share")
            values = [reset["rms"][reset[key]]]
            values.extend(abs(v) if v is not None else None for v in
                          (reset[prefix + "signed_cosine"][k] for k in targets))
            values.extend(reset[field] for field in fields)
            yield f'| {label}, reset | {control} | ' + " | ".join(map(_number, values)) + " |"
            for arm in ARMS:
                summary = model[arm]["summary"]
                values = [summary[rms]["mean"]]
                values.extend(summary[prefix + "absolute_cosine"][k]["mean"] for k in targets)
                values.extend(summary[field]["mean"] for field in fields)
                yield f'| {label}, {arm} | {control} | ' + " | ".join(map(_number, values)) + " |"


def _bends(models):
    yield "## Bends from Black to Midtones"
    yield ""
    yield ("For Tone alone, sample 513 positions per interval through the Midtones input. "
           "Both axes use the distance from Black to White as one unit. A higher geometric "
           "curvature means a tighter bend. The peak location is given in input Jₐ for the "
           "sharpest fit. These sampled peaks are estimates.")
    yield ""
    yield "| Curve | Median peak | Worst peak | Peak location | Min slope | Max slope |"
    yield "|---|---:|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        for arm in ARMS:
            result = models[code][arm]
            s = result["summary"]
            peak = s["peak_curvature"]
            worst = max(result["pairs"], key=lambda p: p["response"]["peak_curvature"])
            yield (f'| {label}, {arm} | {peak["median"]:.3f} | {peak["maximum"]:.3f} | '
                   f'{worst["response"]["peak_source_j"]:.4f} | {s["minimum_slope"]["minimum"]:.4f} | '
                   f'{s["maximum_slope"]["maximum"]:.4f} |')


def markdown(report):
    models = report["models"]
    yield "# B15 Low Midtones and contrast placement"
    yield ""
    yield from _placements(models)
    yield ""
    yield from _losses(models, report["budget"])
    yield ""
    yield from _travel(models)
    yield ""
    yield from _overlaps(models)
    yield ""
    yield from _bends(models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for key in ("chart", "placements", "validation", "validation-grades", "validation-profile",
                "free", "fixed", "baseline", "historical"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--variant", choices=("T12", *b15_model.FAMILIES))
    parser.add_argument("--row", type=Path, action="append")
    args = parser.parse_args()
    if args.row:
        run.pin(0, 4)
        report = collect(run.read(args.baseline), [run.read(path) for path in args.row], run.read(args.historical))
        run.save(args.output_dir, report)
        (args.output_dir / "summary.md").write_text("\n".join(markdown(report)) + "\n")
    elif args.variant == "T12":
        run.save(args.output_dir, replay.replay(args, common_start=COMMON_START))
    else:
        run.save(args.output_dir, replay.replay(args, backend=b15_model, fits=b15_fit, common_start=COMMON_START))


if __name__ == "__main__":
    main()
