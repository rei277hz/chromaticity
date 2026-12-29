"""Replay matched T17 density fits on the holdout and independent charts."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b13_report as replay, b16_fit, b16_model as model
from . import chart, chart_fit, chart_weights, f9_replay, linear, optimizer, xyz


LABELS = {"baseline": "Incoming capacity", "original": "Original Lightness", "shared": "Shared Path"}
STRENGTH, KNEE, LIMIT, TRANSITION, DENSITY = model.OUTPUT


def _checked_pairs(path, d, source, training, starts):
    fit = run.read(path)
    expected = {(g, w) for g, (mode, *_) in training.items() if mode == "aces" for w in run.OBJECTIVES}
    if (fit["path"] != d.path or fit["code"] != d.key or fit["chart"] != source.digest
            or fit["design"] != d.fields() or fit["weight"] != b16_fit.WEIGHT
            or tuple(fit["budget"]) != b16_fit.BUDGET or len(fit["pairs"]) != len(expected)
            or {(p["grade"], p["weight"]) for p in fit["pairs"]} != expected):
        raise ValueError(f"Mismatched {d.key} fit or chart")
    for pair in fit["pairs"]:
        if pair["mode"] != "aces" or sorted(s["start"] for s in pair["starts"]) != list(range(b16_fit.BUDGET[0])):
            raise ValueError(f"Missing ACES starts for {d.key}")
        for start in pair["starts"]:
            key = pair["grade"], pair["weight"], start["start"]
            if starts.setdefault(key, start["initial_unit"]) != start["initial_unit"]:
                raise ValueError(f"Unmatched initial controls for {key}")
    return fit["pairs"]


def _output_controls(row, d, unit, theta):
    # The historical replay reports room on a 0..2 scale for the variable
    # limit. With a fixed boundary the knee has its own entire unit interval.
    if not (theta[LIMIT] == theta[TRANSITION] == 1. and 0. <= theta[KNEE] <= .99999):
        raise ValueError("Invalid T17 compression geometry")
    for i in (LIMIT, TRANSITION):
        del row["output"][replay.name(d, i)]
    room = [unit[KNEE], 1. - unit[KNEE]]
    status = "interior"
    if theta[STRENGTH] == 0.:
        status = "inactive"
    elif min(room) <= replay.EPS:
        status = "endpoint"
    elif min(room) <= .05:
        status = "near"
    row["travel"][replay.name(d, KNEE)] = dict(room=room, status=status)
    # Expose physical Resolve headings alongside the fitter's travel axes.
    for i in (7, 8):
        del row["grade_controls"][replay.name(d, i)]
        row["grade_controls"][linear.NAMES[i]] = float(theta[i])


def _probe(row, d, theta, scene, keep, held, weights):
    """Measure slider response and containment before clipping or display rendering."""
    def render(strength, density):
        edit = theta.copy()
        edit[STRENGTH], edit[DENSITY] = strength, density
        return replay._predict(d, "aces", edit, scene, model)

    # Move 5% of slider travel with the winning edit as close as possible to the midpoint.
    low = float(np.clip(theta[DENSITY] - .05, -1., .9))
    _, left = render(theta[STRENGTH], low)
    _, right = render(theta[STRENGTH], low + .1)
    sample = keep & held
    row["density_rms"] = optimizer.replay_loss(right[sample] - left[sample], weights[sample])**.5
    row["density_interval"] = [low, low + .1]

    # Signed J_A is preserved. The nonnegative AP1 cone only describes the
    # positive half, so count signed inputs separately from containment failures.
    opened, _ = render(0., theta[DENSITY])
    positive = keep & (chart.reference_enter(opened)[:, 0] > 0.)
    row["full_eligible"] = int(positive.sum())
    for prefix, density in (("full", theta[DENSITY]), ("darkest", 1.)):
        result, _ = render(1., density)
        least = result[positive].min(axis=1)
        row[prefix + "_negative"] = int((least < 0.).sum())
        row[prefix + "_minimum"] = float(least.min())


def _summary(rows):
    summary = replay._summary(rows)
    for key in ("full_eligible", "full_negative", "darkest_negative"):
        summary[key] = sum(r[key] for r in rows)
    for key in ("full_minimum", "darkest_minimum"):
        summary[key] = min(r[key] for r in rows)
    summary["density_rms"] = fmean(r["density_rms"] for r in rows)
    summary["iteration_limits"] = sum(s["iterations"] >= b16_fit.BUDGET[1] for r in rows for s in r["starts"])
    return summary


def _charts(args):
    source = xyz.load_chart(args.chart)
    external = xyz.load_chart(args.validation)
    if source.digest == external.digest or external.size != 512:
        raise ValueError("Expected separate training and independent charts")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    independent = external.pixels @ linear.XYZ_D65_TO_AP1.T
    training = f9_replay._grades(args, source)
    photo, _ = chart_weights.load_profile(args.validation_profile, external)
    validation, digests = {}, {}
    for grade, (mode, *_) in training.items():
        if mode != "aces":
            continue
        path = args.validation_grades / (grade + ".exr")
        digests[grade] = sha256(path.read_bytes()).hexdigest()
        pixels = xyz.read_image(path, external.size)
        keep = run.alt_dataset.rec709_mask(pixels)
        weights = chart_weights._normalize(photo * keep, external)
        validation[grade] = chart_fit.target_coordinates(pixels[keep], mode), keep, weights[keep]
    return source, external, scene, independent, training, validation, digests


def compare(args):
    run.pin(0, 1)
    source, external, scene, independent, training, validation, digests = _charts(args)
    models, starts = {}, {}
    for path in b16_fit.PATHS:
        d = model.design(path)
        pairs = []
        for fit in _checked_pairs(getattr(args, path), d, source, training, starts):
            grade = fit["grade"]
            row = replay._replay(d, fit, training[grade], validation[grade], scene, independent, source, model)
            theta = np.asarray(model.decode(np.asarray(fit["unit"]), d.mask("aces"), d))
            _output_controls(row, d, fit["unit"], theta)
            _, _, keep, weights = training[grade]
            _probe(row, d, theta, scene, keep, source.holdout, weights[fit["weight"]])
            pairs.append(row)
        models[path] = dict(code=d.key, design=d.fields(), pairs=pairs, summary=_summary(pairs))
        models[path]["vs_baseline"] = replay._compare(pairs, models["baseline"]["pairs"])
    models["shared"]["vs_original"] = replay._compare(models["shared"]["pairs"], models["original"]["pairs"])
    return dict(models=models, chart=source.digest, validation_chart=external.digest, validation_grades=digests,
                budget=b16_fit.BUDGET, penalty=b16_fit.WEIGHT, matched_starts=len(starts))


def markdown(result):
    lines = [
        "# B16 · T17 Density paths", "",
        "Seven ACES looks use photo and uniform weights. Each model starts from the same two edits "
        "per pair with up to 25 iterations, a 0.008 Grade travel penalty and fixed T17 landmarks. "
        "Every path uses the same compact AP1 boundary. Training alone selects the settings.", "",
        "Changes are means of paired percentage changes in squared perceptual error relative to "
        "incoming capacity. Lower is better. Wins count lower errors in the 14 comparisons.", "",
        "| Path | Photo holdout | Uniform holdout | Holdout | Independent | Holdout wins | Independent wins |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for path, item in result["models"].items():
        c = item["vs_baseline"]
        lines.append(f"| {LABELS[path]} | {c['photo']['holdout']:+.2f}% | {c['uniform']['holdout']:+.2f}% "
                     f"| {c['holdout']:+.2f}% | {c['validation']:+.2f}% | {c['wins']} | {c['validation_wins']} |")
    direct = result["models"]["shared"]["vs_original"]
    lines += [
        "", f"Shared Path versus Original Lightness changed holdout loss by {direct['holdout']:+.2f}% "
        f"and independent loss by {direct['validation']:+.2f}%.", "",
        "## Before clipping", "",
        "Fitted counts cover retained pixels on both halves of the 256 chart. Full Strength counts "
        "use only pixels entering Output with positive J_A. The last probe also forces Density to +1. "
        "Each count records pixels with any negative AP1 channel at the selected settings.", "",
        "| Path | Negative at fit | Negative at full Strength | Negative at full Strength and Density +1 |",
        "|---|---:|---:|---:|",
    ]
    for path, item in result["models"].items():
        s = item["summary"]
        lines.append(f"| {LABELS[path]} | {s['negative']:,}/{s['retained']:,} | "
                     f"{s['full_negative']:,}/{s['full_eligible']:,} | "
                     f"{s['darkest_negative']:,}/{s['full_eligible']:,} |")
    lines += [
        "", "## Slider behavior", "",
        "Sensitivity is the mean holdout RMS perceptual change for a Density move of 0.10 "
        "at fitted Strength. The interval centers on each fit where possible. Travel counts active "
        "controls away from intentional reset endpoints. Near means within 5% of an endpoint, "
        "excluding exact hits. Linear travel uses the fitter’s rotation and separation coordinates.", "",
        "| Path | Density RMS | Endpoint hits | Near | Starts reaching 25 iterations | Open round-trip failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for path, item in result["models"].items():
        s = item["summary"]
        hits = ", ".join(f"{name} × {count}" for name, count in sorted(s["endpoints"].items())) or "None"
        lines.append(f"| {LABELS[path]} | {s['density_rms']:.5f} | {hits} | {sum(s['near'].values())} | "
                     f"{s['iteration_limits']}/{result['matched_starts']} | {s['roundtrip_failures']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "validation", "validation-grades", "validation-profile", *b16_fit.PATHS):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    result = compare(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
