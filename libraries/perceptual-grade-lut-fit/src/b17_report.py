"""Compare bounded T17 shoulders against each other and the matched B16 Density fits."""
import argparse
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b13_report as replay, b16_model, b16_report as previous
from . import b17_capacity, b17_fit, b17_model as model, chart, linear, optimizer


def _physical(d, theta, mode):
    grade, _ = replay.physical(d, theta, "xyz")
    # The fitted linear axes are reported as separate DCTL headings.
    for i in (7, 8):
        del grade[replay.name(d, i)]
        grade[linear.NAMES[i]] = float(theta[i])
    return grade, {replay.name(d, i): float(theta[i]) for i in model.OUTPUT if i != model.UNUSED}


def _output_controls(row, d, unit, theta):
    # B17 has independent Output ranges. The old Knee/Limit coupling and
    # the bypass test on the former Strength slot no longer apply.
    active = d.mask("aces")
    for i in model.OUTPUT:
        if active[i]:
            room = [unit[i], 1. - unit[i]]
            status = "endpoint" if min(room) <= replay.EPS else "near" if min(room) <= .05 else "interior"
            row["travel"][replay.name(d, i)] = dict(room=room, status=status)
    if d.model == "A":
        first, second = b17_capacity.to_b(theta[model.KNEE], theta[model.EDGE])
        row["output_b"] = dict(row["output"], compression_knee=float(first), compression_edge=float(second))


def _probe(row, d, theta, scene, keep, held, weights):
    def render(index, value):
        edit = theta.copy()
        edit[index] = value
        return replay._predict(d, "aces", edit, scene, model)

    sample = keep & held
    row["shape_rms"] = 0.
    for name, index in (("density", model.DENSITY), ("shape", model.SHAPE)):
        if not d.mask("aces")[index]:
            continue
        # Match B16's 5% slider move, centered on the winning setting where possible.
        low = float(np.clip(theta[index] - .05, -1., .9))
        _, left = render(index, low)
        _, right = render(index, low + .1)
        row[name + "_rms"] = optimizer.replay_loss(right[sample] - left[sample], weights[sample])**.5
        row[name + "_interval"] = [low, low + .1]

    opened, _ = replay._predict(d, "xyz", theta, scene, model)
    positive = keep & (chart.reference_enter(opened)[:, 0] > 0.)
    row["full_eligible"] = int(positive.sum())
    for prefix, density in (("full", theta[model.DENSITY]), ("darkest", 1.), ("brightest", -1.)):
        result, _ = render(model.DENSITY, density)
        least = result[positive].min(axis=1)
        row[prefix + "_negative"] = int((least < 0.).sum())
        row[prefix + "_minimum"] = float(least.min())


def _baselines(path, source, external, digests):
    old = run.read(path)
    if (old["chart"] != source.digest or old["validation_chart"] != external.digest
            or old["validation_grades"] != digests or tuple(old["budget"]) != b17_fit.BUDGET
            or old["penalty"] != b17_fit.WEIGHT):
        raise ValueError("B16 and B17 need matched charts, grades and fitting budgets")
    models = {}
    for path in b17_fit.PATHS:
        ref = old["models"][path]
        design = b16_model.design(path)
        if ref["code"] != design.key or ref["design"] != design.fields():
            raise ValueError("Incorrect B16 reference model")
        models[design.key] = {k: ref[k] for k in ("code", "design", "pairs", "summary")}
        models[design.key]["vs_baseline"] = replay._compare(ref["pairs"], ref["pairs"])
    return models


def compare(args):
    run.pin(0, 1)
    source, external, scene, independent, training, validation, digests = previous._charts(args)
    fits = {(family, path): Path(file) for family, path, file in args.fit}
    if set(fits) != set(b17_fit.ARMS) or len(fits) != len(args.fit):
        raise ValueError("Expected one fit for each B17 shoulder and Density path")
    models = _baselines(args.b16, source, external, digests)
    starts = {}
    for family, path in b17_fit.ARMS:
        d = model.design(family, path)
        pairs = []
        for fit in previous._checked_pairs(fits[family, path], d, source, training, starts):
            grade = fit["grade"]
            row = replay._replay(d, fit, training[grade], validation[grade], scene, independent, source, model,
                                 physical_controls=_physical)
            theta = np.asarray(model.decode(np.asarray(fit["unit"]), d.mask("aces"), d))
            _output_controls(row, d, fit["unit"], theta)
            _, _, keep, weights = training[grade]
            _probe(row, d, theta, scene, keep, source.holdout, weights[fit["weight"]])
            pairs.append(row)
        summary = previous._summary(pairs)
        summary.update(shape_rms=fmean(r["shape_rms"] for r in pairs),
                       brightest_negative=sum(r["brightest_negative"] for r in pairs),
                       brightest_minimum=min(r["brightest_minimum"] for r in pairs))
        key = family + "-" + path
        models[key] = dict(code=d.key, design=d.fields(), pairs=pairs, summary=summary,
                           vs_baseline=replay._compare(pairs, models["B16-" + path]["pairs"]))
        models[key]["vs_simple"] = replay._compare(pairs, models["A-" + path]["pairs"])

    # A single reference makes the ranking independent of which Density path
    # the corresponding B16 fit happened to favor.
    for item in models.values():
        item["vs_original"] = replay._compare(item["pairs"], models["B16-original"]["pairs"])
    simple = min(("A-" + path for path in b17_fit.PATHS), key=lambda k: models[k]["vs_original"]["holdout"])
    winner = min((f"{family}-{path}" for family, path in b17_fit.ARMS),
                 key=lambda k: models[k]["vs_original"]["holdout"])
    return dict(models=models, chart=source.digest, validation_chart=external.digest, validation_grades=digests,
                budget=b17_fit.BUDGET, penalty=b17_fit.WEIGHT, matched_starts=len(starts),
                simple=simple, winner=winner, vs_best_simple=replay._compare(models[winner]["pairs"],
                                                                           models[simple]["pairs"]))


def _label(key):
    family, path = key.split("-")
    return ("A/B" if family == "A" else family) + " · " + previous.LABELS[path]


def markdown(result):
    models, best, simple = result["models"], result["winner"], result["simple"]
    change = result["vs_best_simple"]
    lines = [
        "# B17 · T17 bounded shoulders", "",
        f"**Best simple layout** is {_label(simple)}. **Best B17 holdout** is {_label(best)}. "
        "The ranking uses mean paired holdout changes against B16 Original Lightness. "
        "The independent chart is reserved for confirmation.", "",
    ]
    if simple != best:
        same_path = models[best]["vs_simple"]
        lines += [
            f"The leading layout changed mean paired holdout error by {change['holdout']:+.2f}% "
            f"and independent error by {change['validation']:+.2f}% relative to the best simple layout. "
            f"It won {change['wins']}/14 holdout pairs and {change['validation_wins']}/14 independent pairs. "
            + ("Both charts favor the extra slider on average."
               if same_path["validation"] < 0. and same_path["holdout"] < 0.
               else "The extra slider did not improve both charts on the same Density path."), "",
        ]
    else:
        lines += ["Neither additional slider improved the best simple layout’s average holdout ranking.", ""]
    lines += [
        "Seven ACES looks use photo and uniform weights. Each of the six new fits uses the same T17 "
        "landmarks and two starting Grades as B16, with up to 25 iterations per start and a 0.008 Grade "
        "travel penalty. Training alone selects edits. B17 starts match B16 at 100% gamut input and "
        "always enable compression. Layout B uses the exact A curves in different coordinates. "
        "Its equivalent slider settings are included in each A fit.", "",
        "## Changes in squared perceptual error", "",
        "Values are means of paired percentage changes. Lower is better. Rank uses B16 Original Lightness "
        "for all layouts. The next four columns use B16 with the same Density path. The last two isolate "
        "the effect of C’s Shape or D’s Tail against A/B on the same path.", "",
        "| Layout and path | Rank (holdout) | Photo holdout | Uniform holdout | Holdout | Independent | Holdout vs A/B | Independent vs A/B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, item in models.items():
        if "vs_simple" not in item:
            continue
        c, a = item["vs_baseline"], item["vs_simple"]
        lines.append(f"| {_label(key)} | {item['vs_original']['holdout']:+.2f}% "
                     f"| {c['photo']['holdout']:+.2f}% | {c['uniform']['holdout']:+.2f}% "
                     f"| {c['holdout']:+.2f}% | {c['validation']:+.2f}% | "
                     f"{a['holdout']:+.2f}% | {a['validation']:+.2f}% |")
    lines += [
        "", "## Pre-clipping AP1 channels", "",
        "The first column counts all retained pixels with any negative channel, including signed lightness. "
        "Remaining columns restrict inputs to positive lightness and force full compression for B16. "
        "B17 uses the fitted shoulder. B16 did not probe Density −1.", "",
        "| Layout and path | All at fit | Positive at fitted Density | Density −1 | Density +1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, item in models.items():
        s = item["summary"]
        bright = f"{s['brightest_negative']:,}" if "brightest_negative" in s else "—"
        lines.append(f"| {_label(key)} | {s['negative']:,}/{s['retained']:,} | "
                     f"{s['full_negative']:,}/{s['full_eligible']:,} | {bright} | {s['darkest_negative']:,} |")
    lines += [
        "", "## Control sensitivity and travel", "",
        "Sensitivity measures the mean holdout RMS perceptual change over a 0.10 slider move, "
        "centered where possible. A/B travel uses A coordinates. Near means within 5% of an endpoint, "
        "excluding exact hits and intentionally inactive controls. Linear travel uses rotation and separation. "
        "Capped starts make this ranking provisional.", "",
        "| Layout and path | Density RMS | Shape or Tail RMS | Endpoint hits | Near | Capped starts | Open round-trip failures |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for key, item in models.items():
        s = item["summary"]
        shape = f"{s['shape_rms']:.6f}" if key.startswith(("C-", "D-")) else "—"
        hits = ", ".join(f"{name} × {count}" for name, count in sorted(s["endpoints"].items())) or "None"
        lines.append(f"| {_label(key)} | {s['density_rms']:.6f} | {shape} | {hits} | {sum(s['near'].values())} | "
                     f"{s['iteration_limits']}/{result['matched_starts']} | {s['roundtrip_failures']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "validation", "validation-grades", "validation-profile", "b16"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--fit", nargs=3, action="append", required=True)
    args = parser.parse_args()
    result = compare(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
