"""Compare adjustable and fixed shoulders with B16 Original Lightness."""
import argparse
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b13_report as replay, b16_fit, b16_model, b16_report as previous
from . import b18_model as model, linear, optimizer


LABELS = {"original": "B16 Original Lightness", "power": "Power", "pivot": "Pivot", "tail": "Tail",
          "full": "B16 fixed at full Strength", "off": "No compression"}


def _physical(d, theta, mode):
    grade, _ = replay.physical(d, theta, "xyz")
    for i in (7, 8):
        del grade[replay.name(d, i)]
        grade[linear.NAMES[i]] = float(theta[i])
    output = [model.STRENGTH, model.KNEE, model.DENSITY]
    if d.mask(mode)[model.SHAPE]:
        output.append(model.SHAPE)
    return grade, {replay.name(d, i): float(theta[i]) for i in output}


def _travel(row, d, unit, theta):
    # Report independent travel in the slider's own range. At bypass the
    # other three controls have no effect. Strength zero itself is reset.
    for i in model.OUTPUT:
        if not d.mask("aces")[i]:
            continue
        room = [unit[i], 1. - unit[i]]
        if theta[model.STRENGTH] == 0.:
            status = "default" if i == model.STRENGTH else "inactive"
        elif min(room) <= replay.EPS:
            status = "endpoint"
        else:
            status = "near" if min(room) <= .05 else "interior"
        row["travel"][replay.name(d, i)] = dict(room=room, status=status)


def _isolate(row, d, theta, frozen, training, validation, scene, independent, source):
    """Measure Shape directly, separately from refitting all Grade controls."""
    _, target, keep, weights = training
    weight = row["weight"]
    sample = keep & source.holdout
    mass = weights[weight]

    def predict(values, shape, pixels=scene):
        edit = values.copy()
        edit[model.SHAPE] = shape
        return replay._predict(d, "aces", edit, pixels, model)[1]

    def scores(values, shape):
        error = predict(values, shape)[keep] - target
        return {key: optimizer.replay_loss(error[half[keep]], mass[keep & half])
                for key, half in zip(replay.PARTS[:2], source.halves(), strict=True)}

    def complete(values, shape, losses):
        expected, retained, photo = validation
        residual = predict(values, shape, independent)[retained] - expected
        return dict(grade=row["grade"], weight=weight, mode="aces", shape=shape, **losses,
                    validation=optimizer.replay_loss(residual, photo if weight == "photo" else None))

    # First disable Shape on the winning B18 edit. Then try just Shape
    # on the B16 winner, with no other controls moving. Select on training
    # loss alone, giving the neutral position preference on exact ties.
    row["neutral"] = complete(theta, 0., scores(theta, 0.))
    probes = [(z, scores(frozen, z)) for z in (0., -.25, .25, -.5, .5, -.75, .75, -1., 1.)]
    z, losses = min(probes, key=lambda pair: pair[1]["fit"])
    row["frozen"] = complete(frozen, z, losses)
    row["frozen_train"] = [[z, stats["fit"]] for z, stats in probes]
    low = float(np.clip(theta[model.SHAPE] - .05, -1., .9))
    difference = predict(theta, low + .1)[sample] - predict(theta, low)[sample]
    row["shape_rms"] = optimizer.replay_loss(difference, mass[sample])**.5


def _bypass(ref, off, original, frozen, training, validation, scene, independent, source):
    """Separate removing compression from learning a different Grade without it."""
    def objective(row):
        if row["start"] is None:
            # The solver also considers the unpenalized reset edit.
            return row["fit"]
        start, = [s for s in row["starts"] if s["start"] == row["start"]]
        return start["objective"]

    fixed, selected = [], []
    chosen_off = 0
    bypass = {(r["grade"], r["weight"]): r for r in off}
    for row in ref:
        grade, weight = row["grade"], row["weight"]
        key = grade, weight
        # Bypass is a valid point in B16. Give it a separate training run
        # with Strength locked, then choose without using either test set.
        use_off = objective(bypass[key]) <= objective(row)
        chosen_off += int(use_off)
        selected.append(bypass[key] if use_off else row)
        theta = frozen[key].copy()
        theta[model.STRENGTH] = 0.
        _, target, keep, weights = training[grade]
        rgb, coords = replay._predict(original, "aces", theta, scene, model)
        error = coords[keep] - target
        scores = {part: optimizer.replay_loss(error[half[keep]], weights[weight][keep & half])
                  for part, half in zip(replay.PARTS[:2], source.halves(), strict=True)}
        expected, retained, photo = validation[grade]
        raw, after = replay._predict(original, "aces", theta, independent, model)
        _, before = replay._predict(original, "aces", frozen[key], independent, model)
        mass = photo if weight == "photo" else None
        before_loss = optimizer.replay_loss(before[retained] - expected, mass)
        if not np.isclose(before_loss, row["validation"], rtol=1.e-7, atol=1.e-9):
            raise ValueError("Frozen B16 independent replay mismatch")
        scores["validation"] = optimizer.replay_loss(after[retained] - expected, mass)
        # Split the error change using the same pixels and normalization on
        # both sides. A negative channel identifies a group, not a cause.
        negative = (raw[retained] < 0.).any(axis=1)
        delta = np.sum((after[retained] - expected)**2 - (before[retained] - expected)**2, axis=1)
        contribution = 100. * np.average(delta * negative, weights=mass) / before_loss
        fixed.append(dict(grade=grade, weight=weight, mode="aces", **scores,
                          negative=int((rgb[keep] < 0.).any(axis=1).sum()),
                          negative_contribution=float(contribution)))
    return dict(fixed=fixed, fixed_vs_b16=replay._compare(fixed, ref),
                negative_contribution=fmean(r["negative_contribution"] for r in fixed),
                chosen_off=chosen_off,
                selected_vs_off=replay._compare(selected, off), selected_vs_b16=replay._compare(selected, ref))


def compare(args):
    run.pin(0, 1)
    source, external, scene, independent, training, validation, digests = previous._charts(args)
    old = run.read(args.b16)
    if (old["chart"] != source.digest or old["validation_chart"] != external.digest
            or old["validation_grades"] != digests or tuple(old["budget"]) != b16_fit.BUDGET
            or old["penalty"] != b16_fit.WEIGHT):
        raise ValueError("Unmatched B16 charts or budget")
    original = b16_model.design("original")
    base = old["models"]["original"]
    if base["code"] != original.key or base["design"] != original.fields():
        raise ValueError("Expected B16 Original Lightness")
    ref = base["pairs"]
    ref_losses = {(r["grade"], r["weight"]): r["fit"] for r in ref}
    models = {"original": dict(code=original.key, pairs=ref, summary=base["summary"],
                               vs_baseline=replay._compare(ref, ref))}
    starts = {}
    ref_fits = previous._checked_pairs(args.original, original, source, training, starts)
    frozen = {(r["grade"], r["weight"]): np.asarray(model.decode(np.asarray(r["unit"]),
                                                                original.mask("aces"), original))
              for r in ref_fits}
    fits = {name: Path(path) for name, path in args.fit}
    if set(fits) != set(model.ARMS) or len(fits) != len(args.fit):
        raise ValueError("Expected one fit per B18 variant")
    zero = {name: Path(path) for name, path in args.zero}
    if set(zero) != {"original", *model.SHAPES} or len(zero) != len(args.zero):
        raise ValueError("Expected a bypass start on B16 and each adjustable shoulder")

    def evaluate(family, file, *, bypass):
        d = original if family == "original" else model.design(family)
        active = d.mask("aces")
        initial = {}
        fitted = previous._checked_pairs(file, d, source, training, initial)
        for key, z in initial.items():
            expected = np.where(active, starts[key], d.origin)
            expected[model.SHAPE] = d.origin[model.SHAPE]
            if bypass:
                expected[model.STRENGTH] = 0.
            if not np.array_equal(z, expected):
                raise ValueError(f"Unmatched starting edit for {d.key} / {key}")
        pairs = []
        for fit in fitted:
            grade, weight = fit["grade"], fit["weight"]
            row = replay._replay(d, fit, training[grade], validation[grade], scene, independent,
                                 source, model, physical_controls=_physical)
            theta = np.asarray(model.decode(np.asarray(fit["unit"]), active, d))
            _travel(row, d, fit["unit"], theta)
            if family in model.SHAPES and not bypass:
                _isolate(row, d, theta, frozen[grade, weight], training[grade], validation[grade],
                         scene, independent, source)
                if not np.isclose(row["frozen_train"][0][1], ref_losses[grade, weight], rtol=1.e-7, atol=1.e-9):
                    raise ValueError("Shape zero must reproduce the B16 training score")
            pairs.append(row)
        summary = replay._summary(pairs)
        summary["iteration_limits"] = sum(s["iterations"] >= b16_fit.BUDGET[1]
                                          for row in pairs for s in row["starts"])
        result = dict(code=d.key, design=d.fields(), pairs=pairs, summary=summary,
                      vs_baseline=replay._compare(pairs, ref))
        if family in model.SHAPES and not bypass:
            summary["shape_rms"] = fmean(row["shape_rms"] for row in pairs)
            result["vs_neutral"] = replay._compare(pairs, [r["neutral"] for r in pairs])
            result["frozen_vs_baseline"] = replay._compare([r["frozen"] for r in pairs], ref)
        return result

    for family in model.ARMS:
        models[family] = evaluate(family, fits[family], bypass=False)
    zero_starts = {}
    for family in ("original", *model.SHAPES):
        arm = evaluate(family, zero[family], bypass=True)
        zero_starts[family] = arm
        arm["vs_off"] = replay._compare(arm["pairs"], models["off"]["pairs"])
        arm["vs_zero_original"] = replay._compare(arm["pairs"], zero_starts["original"]["pairs"])
        arm["enabled"] = sum(r["output"]["compression_strength"] > 0. for r in arm["pairs"])
    bypass = _bypass(ref, models["off"]["pairs"], original, frozen, training, validation,
                     scene, independent, source)
    return dict(models=models, zero_starts=zero_starts, bypass=bypass, chart=source.digest,
                validation_chart=external.digest, validation_grades=digests,
                budget=b16_fit.BUDGET, penalty=b16_fit.WEIGHT, matched_starts=len(starts))


def markdown(result):
    models = result["models"]
    lines = [
        "# B18 · Adjustable shoulders with B16 Original Lightness", "",
        "All edits pass through the same ACES 2.0 Rec.709 display transform, including the AP1 input "
        "clamp. Negative AP1 counts describe the signal entering ACES. They carry no separate penalty.", "",
        "## Short refits", "",
        "Seven ACES looks × two weightings, two matched Grade starts and 25 iterations per start. "
        "Training with the B16 Grade travel penalty of 0.008 selects each edit. Each new shoulder starts "
        "at the B16 curve. Full Strength and no compression are separate refits with Strength fixed.", "",
        "Mean paired percentage changes in squared perceptual error relative to B16 Original Lightness. "
        "Lower is better. Wins count lower errors over 14 pairs.", "",
        "| Variant | Training | Photo holdout | Uniform holdout | Holdout | Independent | Wins, held / independent |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in model.ARMS:
        c = models[key]["vs_baseline"]
        lines.append(f"| {LABELS[key]} | {c['fit']:+.3f}% | {c['photo']['holdout']:+.3f}% | "
                     f"{c['uniform']['holdout']:+.3f}% | {c['holdout']:+.3f}% | "
                     f"{c['validation']:+.3f}% | {c['wins']} / {c['validation_wins']} |")
    bypass = result["bypass"]
    fixed, selected = bypass["fixed_vs_b16"], bypass["selected_vs_off"]
    negative = bypass["negative_contribution"]
    lines += [
        "", "## Switching compression off on existing B16 edits", "",
        f"With the 60 Grade controls frozen, setting Strength to zero changed holdout error by "
        f"{fixed['holdout']:+.3f}% and independent error by {fixed['validation']:+.3f}% "
        f"({fixed['validation_wins']}/14 independent wins). On the independent chart, samples with a "
        f"negative AP1 channel at bypass contributed {negative:+.3f} percentage points to the change. "
        f"The remaining samples contributed {fixed['validation'] - negative:+.3f} points.", "",
        f"Choosing between the B16 and fixed-off refits by penalized training loss selected bypass "
        f"{bypass['chosen_off']}/14 times. With this doubled search budget, error relative to fixed-off "
        f"changed by {selected['holdout']:+.3f}% on holdout and {selected['validation']:+.3f}% "
        "on the independent chart.",
    ]
    lines += [
        "", "## What Shape changes on its own", "",
        "The first pair of columns freezes the B16 winners and tunes only Shape on a grid from −1 to +1 "
        "in steps of 0.25, selected on training loss. The second pair compares each refitted B18 edit "
        "against the same edit with Shape reset to zero. Sensitivity is mean RMS perceptual movement on "
        "the holdout for a 0.10 Shape adjustment at fitted settings.", "",
        "| Shape | Frozen holdout | Frozen independent | Refit vs reset holdout | Refit vs reset independent | Sensitivity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in model.SHAPES:
        arm = models[key]
        f, r = arm["frozen_vs_baseline"], arm["vs_neutral"]
        lines.append(f"| {LABELS[key]} | {f['holdout']:+.4f}% | {f['validation']:+.4f}% | "
                     f"{r['holdout']:+.4f}% | {r['validation']:+.4f}% | {arm['summary']['shape_rms']:.6f} |")
    lines += [
        "", "## Starting from bypass", "",
        "The initial comparison starts adjustable Strength at 0.55 and 0.25. In this follow-up, both "
        "starts use zero Strength with the same initial Grades and 25 iterations. The optimizer can "
        "enable compression. The first comparison uses the fixed-off refit as the reference. The "
        "second uses B16 with the same zero starts. Enabled counts fitted Strength above zero.", "",
        "| Variant | Enabled | Holdout vs off | Independent vs off | Holdout vs B16 zero start | Independent vs B16 zero start |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, arm in result["zero_starts"].items():
        off, same = arm["vs_off"], arm["vs_zero_original"]
        lines.append(f"| {LABELS[key]} | {arm['enabled']}/14 | {off['holdout']:+.3f}% | "
                     f"{off['validation']:+.3f}% | {same['holdout']:+.3f}% | {same['validation']:+.3f}% |")
    lines += [
        "", "## Control travel", "",
        "Hits exclude fixed controls, inactive controls and deliberate reset endpoints. Near counts "
        "additional sliders within 5% of the limit. Capped starts make this comparison provisional.", "",
        "| Variant | Negative pixels before ACES | Endpoint hits | Near | Capped starts | Open round-trip failures |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for key, arm in [*models.items(), *result["zero_starts"].items()]:
        s = arm["summary"]
        label = LABELS[key] + (" (zero start)" if "vs_off" in arm else "")
        hits = ", ".join(f"{name} × {n}" for name, n in sorted(s["endpoints"].items())) or "None"
        lines.append(f"| {label} | {s['negative']:,}/{s['retained']:,} | {hits} | "
                     f"{sum(s['near'].values())} | {s['iteration_limits']}/{result['matched_starts']} | "
                     f"{s['roundtrip_failures']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "validation", "validation-grades", "validation-profile", "b16", "original"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--fit", nargs=2, action="append", required=True)
    parser.add_argument("--zero", nargs=2, action="append", required=True)
    args = parser.parse_args()
    result = compare(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
