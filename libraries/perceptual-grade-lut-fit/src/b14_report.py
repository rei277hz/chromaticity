"""Compare the T14 toe, its placement ablation and the frozen B13 T12 replay."""
import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import fmean, median

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, alt_tone, b02_tone
from . import b13_model, b13_report as prior, b14_fit, b14_model, f9_model


BASE, MATCHED, PLACED = "B13-T12", "B14-matched", "B14-T14"
LABELS = {BASE: "T12", MATCHED: "T14 at T12 landmarks", PLACED: "T14 refitted"}
ARMS = ("free", "fixed")
NEIGHBORS = ("midtone_contrast", "input_midtones_ev", "merged_black_level")
WATCH = ("exposure", "input_shadows_ev", "shadow_contrast", "toe_contrast",
         *NEIGHBORS, "input_highlights_ev")
SAMPLES = 1025
EV_TOLERANCE = 1.e-10


def _responses(design, baseline, rows):
    """Differentiate actual neutral brightness with all other physical sliders held fixed."""
    backend = b13_model if baseline else b14_model
    slope = "shadow_contrast" if baseline else "toe_contrast"
    names = (slope, *NEIGHBORS) + (("input_shadows_ev",) if baseline else ())
    inputs = (*names, "input_highlights_ev")
    controls = [[row["grade_controls"][k] for k in inputs] for row in rows]
    target = alt_order_knots.knots(design.locations)[0]
    reset = jnp.asarray(design.reset)
    h = jnp.linspace(0., 100., SAMPLES)

    def brightness(values):
        # The replay already converted Black Level to physical J_A. All
        # source offsets are relative to this design's own destinations.
        theta = reset.at[alt_tone.SHADOW].set(values[0]).at[alt_tone.FIT].set(values[1])
        theta = theta.at[10].set(reset[10] * jnp.exp2(values[2]))
        theta = theta.at[11].set(reset[11] * jnp.exp2(values[-1]))
        if baseline:
            theta = theta.at[9].set(reset[9] * jnp.exp2(values[4]))
        curve = backend.prepare(theta, target, design.variant)
        toned = b02_tone.remap(h, curve, 12) if baseline else b14_model.remap(h, curve)
        return f9_model.black_j(design, toned, values[3], design.locations[6], design.locations[9])

    probes = jnp.asarray([[0.] * len(inputs), *controls])
    jacobian = np.asarray(jax.jit(jax.vmap(jax.jacfwd(brightness)))(probes))
    if not np.isfinite(jacobian).all():
        raise ValueError("Nonfinite brightness sensitivities")
    return [_overlap(names, matrix[:, :len(names)]) for matrix in jacobian]


def _overlap(names, matrix):
    """Use a common three-control projection even though T12 also has Input Shadows."""
    norms = np.linalg.norm(matrix, axis=0)
    unit = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0.)
    rms = dict(zip(names, (norms / np.sqrt(SAMPLES)).tolist(), strict=True))
    cosines = {}
    for i, name in enumerate(names[1:], 1):
        value = float(np.clip(unit[:, 0] @ unit[:, i], -1., 1.))
        cosines[name] = value if norms[0] and norms[i] else None
    others = unit[:, 1:1 + len(NEIGHBORS)]
    weights = np.linalg.lstsq(others, unit[:, 0], rcond=None)[0]
    explained = float(np.clip(np.sum((others @ weights)**2), 0., 1.))
    return dict(slope=names[0], rms=rms, signed_cosine=cosines,
                joint_share=explained if norms[0] else None)


def _distribution(numbers):
    values = [v for v in numbers if v is not None]
    if not values:
        return dict(count=0, mean=None, median=None, minimum=None, maximum=None)
    return dict(count=len(values), mean=fmean(values), median=median(values),
                minimum=min(values), maximum=max(values))


def _diagnostics(model):
    baseline = model["code"] == BASE
    backend = b13_model if baseline else b14_model
    design = backend.Design(**model["design"], variant=model["variant"],
                            shared_nits=tuple(map(tuple, model["shared_nits"])))
    low, high = design.ev_limits
    model["ev_limits"] = {prior.name(design, i): [float(low[i - 9]), float(high[i - 9])]
                          for i in range(9 if baseline else 10, 12)}
    pairs = [r for arm in ARMS for r in model[arm]["pairs"]]
    reset, *fitted = _responses(design, baseline, pairs)
    model["reset_response"] = reset
    for row, response in zip(pairs, fitted, strict=True):
        row["response"] = response
    for arm in ARMS:
        result = model[arm]
        rows = result["pairs"]
        summary = result["summary"]
        summary["slope_rms"] = _distribution(r["response"]["rms"][reset["slope"]] for r in rows)
        summary["joint_share"] = _distribution(r["response"]["joint_share"] for r in rows)
        summary["absolute_cosine"] = {
            k: _distribution(abs(v) if v is not None else None
                             for v in (r["response"]["signed_cosine"][k] for r in rows))
            for k in reset["signed_cosine"]
        }
        summary["control_travel"] = {}
        for k in WATCH:
            if k not in rows[0]["grade_controls"]:
                continue
            summary["control_travel"][k] = dict(
                values=_distribution(r["grade_controls"][k] for r in rows),
                closest_end=_distribution(min(r["travel"][k]["room"]) for r in rows),
                status=dict(Counter(r["travel"][k]["status"] for r in rows)),
            )


def _key(pair):
    return pair["grade"], pair["mode"], pair["weight"]


def _start_changes(row, ref):
    def starts(pair):
        values = {r["start"]: np.asarray(r["initial_ev"]) for r in pair["starts"]}
        if len(values) != len(pair["starts"]) or len(values) != b14_fit.BUDGET[0]:
            raise ValueError(f"Expected two distinct starts for {_key(pair)}")
        return values

    current, baseline = starts(row), starts(ref)
    if current.keys() != baseline.keys():
        raise ValueError("Unpaired starts")
    return [dict(start=i, delta_ev=(current[i] - baseline[i]).tolist()) for i in sorted(current)]


def _compare(rows, reference):
    """Keep percentage losses paired, including when only the ACES subset is compared."""
    comparison = prior._compare(rows, reference)
    by_key = {_key(r): r for r in reference}
    for row, changes in zip(rows, comparison["pairs"], strict=True):
        ref = by_key[_key(row)]
        changes["starts"] = _start_changes(row, ref)
        changes["exposure_ev"] = row["grade_controls"]["exposure"] - ref["grade_controls"]["exposure"]
        changes["exposure_room"] = min(row["travel"]["exposure"]["room"]) - min(ref["travel"]["exposure"]["room"])
    deltas = np.abs([s["delta_ev"] for c in comparison["pairs"] for s in c["starts"]])
    comparison["initial_ev"] = dict(
        order=["input_midtones_ev", "input_highlights_ev"], tolerance=EV_TOLERANCE,
        count=len(deltas), different=int(np.count_nonzero(np.any(deltas > EV_TOLERANCE, axis=1))),
        max_absolute_delta=deltas.max(axis=0).tolist(),
    )
    comparison["exposure_ev"] = _distribution(c["exposure_ev"] for c in comparison["pairs"])
    comparison["absolute_exposure_ev"] = _distribution(abs(c["exposure_ev"]) for c in comparison["pairs"])
    return comparison


def collect(baseline, rows):
    models = {r["code"]: r for r in (baseline, *rows)}
    if (len(rows) != 2 or set(models) != set(LABELS) or baseline["code"] != BASE
            or models[MATCHED]["tone_j"] != baseline["tone_j"][1:]
            or models[MATCHED]["nits"] != baseline["nits"][1:]
            or tuple(baseline["budget"]) != b14_fit.BUDGET):
        raise ValueError("Expected T12, matched T14 and independently placed T14")
    for code in LABELS:
        model = models[code]
        if (model["variant"] != code.split("-")[1]
                or any(model[k] != baseline[k] for k in
                       ("chart", "validation_chart", "validation_grades", "shared_nits", "budget"))):
            raise ValueError(f"Unmatched source, validation data or budget for {code}")
        for arm in ARMS:
            pairs = model[arm]["pairs"]
            expected = {_key(r) for r in baseline["free"]["pairs"] if arm == "free" or r["mode"] == "aces"}
            if (len(expected) != (18 if arm == "free" else 14) or len(pairs) != len(expected)
                    or {_key(r) for r in pairs} != expected):
                raise ValueError(f"Mismatched grade, mode or objective in {code} {arm}")
            if code != BASE:
                model[arm]["vs_t12"] = _compare(pairs, baseline[arm]["pairs"])
        model["fixed"]["vs_free"] = _compare(model["fixed"]["pairs"], model["free"]["pairs"])
        _diagnostics(model)
    for arm in ARMS:
        models[PLACED][arm]["vs_matched"] = _compare(models[PLACED][arm]["pairs"], models[MATCHED][arm]["pairs"])
    return dict(models=models, chart=baseline["chart"], validation_chart=baseline["validation_chart"],
                budget=baseline["budget"], penalty=b14_fit.WEIGHT,
                response_probe=dict(samples=SAMPLES, uniform_input_j=[0., 100.], stages=["Tone", "Black Level"],
                                    metric="Cosine between local output derivatives with respect to physical controls",
                                    joint_share="Fraction of slope derivative energy projected onto the three neighbors",
                                    neighbors=list(NEIGHBORS)))


def _change(label, values):
    return (f'| {label} | {values["count"]} | {values["fit"]:+.3f}% | {values["holdout"]:+.3f}% | '
            f'{values["validation"]:+.3f}% | {values["wins"]} / {values["validation_wins"]} | '
            f'{values["exposure_ev"]["mean"]:+.3f} | {values["absolute_exposure_ev"]["mean"]:.3f} |')


def _number(value):
    return "—" if value is None else f"{value:.4f}"


def _response_line(label, rms, cosine, joint):
    values = [_number(v) for v in (rms, *(cosine.get(k) for k in (*NEIGHBORS, "input_shadows_ev")), joint)]
    return f'| {label} | ' + ' | '.join(values) + ' |'


def _control_label(name):
    if name == "toe_contrast":
        return "Toe Slope"
    return name.removeprefix("merged_").removesuffix("_ev").replace("_", " ").title()


def markdown(report):
    models = report["models"]
    starts, iterations = report["budget"]
    yield "# T14 toe study"
    yield ""
    yield ("T14 replaces the Shadows knot and its two adjustments with Toe Slope at black. "
           "The matched model keeps T12’s Midtones and Highlights destinations. "
           "The refitted model places those two destinations independently using training data.")
    yield ""
    yield ("| Curve | Midtones Jₐ | Highlights Jₐ | Midtones nits | Highlights nits | Placement iterations |")
    yield "|---|---:|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        model = models[code]
        placement = model["placement"]
        steps = "Inherited" if placement is None else str(placement["iterations"])
        if placement and not placement["converged"]:
            steps += " (unconverged)"
        values = (*model["tone_j"][-2:], *model["nits"][-2:])
        yield f'| {label} | ' + ' | '.join(f'{v:.8f}' for v in values) + f' | {steps} |'
    yield ""
    yield ("The starting offsets are paired by grade, weighting and optimizer start. "
           "The count includes both Transition settings. An offset difference above "
           "10⁻¹⁰ EV in either control counts as a changed start.")
    yield ""
    yield "| Curve | Midtones range (EV) | Highlights range (EV) | Changed vs T12 | Largest absolute Δ (EV) |"
    yield "|---|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        model = models[code]
        ranges = []
        for name in ("input_midtones_ev", "input_highlights_ev"):
            low, high = model["ev_limits"][name]
            ranges.append(f"{low:+.4f} to {high:+.4f}")
        changed, maximum = "—", "—"
        if code != BASE:
            comparisons = [model[arm]["vs_t12"]["initial_ev"] for arm in ARMS]
            changed = f'{sum(v["different"] for v in comparisons)} / {sum(v["count"] for v in comparisons)}'
            maximum = f'{max(max(v["max_absolute_delta"]) for v in comparisons):.3g}'
        yield f'| {label} | {ranges[0]} | {ranges[1]} | {changed} | {maximum} |'
    yield ""
    yield "## Matched losses"
    yield ""
    yield (f"Each grade and weighting used {starts} starts and at most {iterations} iterations per start. "
           "Free Transition covers nine grades with photo and uniform weighting. Fixed Transition sets "
           "the value to one and refits the seven ACES grades. Negative changes mean lower loss. "
           "Each percentage is the mean of within-pair percentage changes. The last two columns give "
           "the mean signed and mean absolute Exposure changes in EV.")
    yield ""
    yield ("| Comparison | Fits | Train | Holdout | Independent | Wins holdout / independent | "
           "Δ Exposure | Absolute Δ |")
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for arm in ARMS:
        for code in (MATCHED, PLACED):
            yield _change(f"{LABELS[code]} vs T12, {arm}", models[code][arm]["vs_t12"])
        yield _change(f"Refitted vs matched T14, {arm}", models[PLACED][arm]["vs_matched"])
    for code, label in LABELS.items():
        yield _change(f"{label}, fixed vs free", models[code]["fixed"]["vs_free"])
    yield ""
    yield "## Control travel and reconstruction"
    yield ""
    yield ("Room measures the closer end of each available control range. Near means within 5% of an end. "
           "An endpoint is within one millionth of the full range. Defaults and inactive controls are "
           "counted separately in the JSON. The inverse check covers the open Grade on the 256² chart. "
           "Its tolerance is the greater of 0.00003 and 0.0001 times the peak absolute input channel.")
    yield ""
    yield "| Curve | Mean Exposure EV | Lowest Exposure room | Endpoints | Near | Inverse failures | Max error / tolerance |"
    yield "|---|---:|---:|---|---|---:|---:|"
    for code, label in LABELS.items():
        for arm in ARMS:
            summary = models[code][arm]["summary"]
            exposure = summary["control_travel"]["exposure"]
            counts = [", ".join(f"{_control_label(k)} × {v}" for k, v in sorted(summary[field].items())) or "None"
                      for field in ("endpoints", "near")]
            yield (f'| {label}, {arm} | {exposure["values"]["mean"]:+.3f} | {exposure["closest_end"]["minimum"]:.2%} | '
                   f'{counts[0]} | {counts[1]} | {summary["roundtrip_failures"]} | {summary["roundtrip_max_ratio"]:.3g} |')
    yield ""
    yield "### Tone and Exposure limits"
    yield ""
    yield ("Only fits at or near a non-default endpoint are listed below. The holdout change compares "
           "the same grade, weighting and Transition setting against T12.")
    yield ""
    hits = []
    for code, label in LABELS.items():
        for arm in ARMS:
            result = models[code][arm]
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
    if hits:
        yield "| Curve | Grade | Weight | Control | Value | Status | Room | Δ holdout |"
        yield "|---|---|---|---|---:|---|---:|---:|"
        yield from hits
    else:
        yield "No Tone or Exposure control reached a non-default endpoint or the 5% zone."
    yield ""
    yield "## Brightness overlap"
    yield ""
    yield (f"At each fit and at reset, sample {SAMPLES:,} neutral input brightnesses uniformly from "
           "black to White (Jₐ 0–100). Differentiate the output of Tone followed by Black Level "
           "while holding all other physical controls fixed. T14 uses Toe Slope and T12 uses Shadow Contrast. "
           "RMS measures the brightness response in Jₐ per stop. The next four columns are absolute "
           "cosines of the sampled derivatives. A value of one means parallel or opposite responses. "
           "Joint share measures the fraction of slope response energy explained by the first three "
           "neighbors together. Fitted rows show means. A dash marks an absent or zero response.")
    yield ""
    yield "| Curve | RMS | Midtone Contrast | Input Midtones | Black Level | Input Shadows | Joint share |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for code, label in LABELS.items():
        model = models[code]
        reset = model["reset_response"]
        cosines = {k: abs(v) if v is not None else None for k, v in reset["signed_cosine"].items()}
        yield _response_line(f"{label}, reset", reset["rms"][reset["slope"]], cosines, reset["joint_share"])
        for arm in ARMS:
            summary = model[arm]["summary"]
            cosines = {k: value["mean"] for k, value in summary["absolute_cosine"].items()}
            yield _response_line(f'{label}, {arm}', summary["slope_rms"]["mean"], cosines,
                                 summary["joint_share"]["mean"])
    yield ""
    yield ("These local responses isolate the neutral curve. Colored inputs and later Grade stages can "
           "change perceived similarity. The JSON retains signed cosines, paired losses, control travel "
           "and the selected physical settings for every fit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for key in ("chart", "placements", "validation", "validation-grades", "validation-profile",
                "free", "fixed", "baseline"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--variant", choices=b14_model.FAMILIES)
    parser.add_argument("--row", type=Path, action="append")
    args = parser.parse_args()
    if args.row:
        run.pin(0, 4)
        report = collect(run.read(args.baseline), [run.read(path) for path in args.row])
        run.save(args.output_dir, report)
        (args.output_dir / "summary.md").write_text("\n".join(markdown(report)) + "\n")
    else:
        run.save(args.output_dir, prior.replay(args, backend=b14_model, fits=b14_fit))


if __name__ == "__main__":
    main()
