"""B26. Replay all native open starts and decompose chart-to-chart error shifts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_effective as study, b25_effective_metrics as metrics
from . import b25_fit, b25_model, b25_replay, chart_fit, f9_model, linear


MODELS = ("a02", "b25")
CHARTS = ("holdout", "validation")
PARTS = ("lightness", "chroma", "hue")


def components(points, target):
    """Polar identity for UCS squared distance, valid even for achromatic colors."""
    radius = np.hypot(points[:, 1], points[:, 2])
    reference = np.hypot(target[:, 1], target[:, 2])
    squared = (points - target)**2
    radial = (radius - reference)**2
    angular = np.maximum(0., squared[:, 1] + squared[:, 2] - radial)
    angular[(radius == 0.) | (reference == 0.)] = 0.
    return np.column_stack((squared[:, 0], radial, angular))


def _record(label, mass, count, contributions, baseline):
    # Both the raw contributions and percentage points add over disjoint cells.
    a, b = contributions
    delta = b - a
    return dict(label=label, count=int(count), mass=float(mass),
                a02=float(a.sum()), b25=float(b.sum()), delta=float(delta.sum()),
                percent=float(100. * delta.sum() / baseline),
                parts=dict(zip(PARTS, (100. * delta / baseline).tolist(), strict=True)),
                conditional=dict(a02=float(a.sum() / mass), b25=float(b.sum() / mass)))


def _partition(labels, index, weights, weighted, baseline):
    n = len(labels)
    counts = np.bincount(index, minlength=n)
    mass = np.bincount(index, weights, minlength=n)
    sums = np.array([np.bincount(index, v, minlength=n) for v in weighted.T]).reshape(2, 3, n)
    return [_record(labels[i], mass[i], counts[i], sums[:, :, i], baseline) for i in np.flatnonzero(counts)]


def breakdown(before, scene, region, names, target, predictions, weights, positions, onset):
    weights = weights / weights.sum()
    weighted = np.column_stack([components(predictions[key], target) for key in MODELS]) * weights[:, None]
    sums = weighted.sum(axis=0).reshape(2, 3)
    baseline = float(sums[0].sum())
    if not np.isfinite(weighted).all() or not 0. < baseline < np.inf:
        raise ValueError("Expected finite paired errors and positive A02 MSE")
    q = metrics.saturation(before)
    ja = before[:, 0]
    hue = np.degrees(np.arctan2(before[:, 2], before[:, 1])) % 360.
    negative = (scene.min(axis=1) < 0.).astype(int)
    signs = ("AP1 nonnegative", "AP1 negative channel")
    tail = ((ja < 25.) & (q >= .7)).astype(int)
    bins = {}

    def add(axis, labels, index):
        bins[axis] = _partition(labels, index, weights, weighted, baseline)

    add("region", names, region)
    add("ap1", signs, negative)
    add("tail", ("Other", "J_A < 25 and q ≥ 0.7"), tail)
    add("region_tail", [f"{name} · {part}" for name in names for part in ("Other", "Dark saturated")],
        region * 2 + tail)
    for axis, labels, index in metrics._axes(q, ja, hue, onset):
        if axis == "joint":
            labels = [f"J_A {j} · q {s} · {h}" for j, s, h in labels]
            signed_labels = [f"{label} · {sign}" for label in labels for sign in signs]
            add("joint_ap1", signed_labels, 2 * index + negative)
        add(axis, labels, index)
    differences = weighted[:, 3:] - weighted[:, :3]
    delta = differences.sum(axis=1)
    extremes = {}
    for key, sign in (("regressions", 1.), ("improvements", -1.)):
        indices = np.argsort(-sign * delta, kind="stable")[:10]
        extremes[key] = [
            dict(pixel=int(positions[i]), region=names[region[i]], mass=float(weights[i]),
                 source_ap1=scene[i].tolist(), ja=float(ja[i]), q=float(q[i]),
                 hue=float(hue[i]) if q[i] else None, delta=float(delta[i]),
                 percent=float(100. * delta[i] / baseline),
                 parts=dict(zip(PARTS, (100. * differences[i] / baseline).tolist(), strict=True)))
            for i in indices if sign * delta[i] > 0.
        ]
    return dict(total=_record("All", 1., len(weights), sums, baseline),
                effective_samples=float(1. / (weights @ weights)), bins=bins, **extremes)


def decompose(first, second):
    """Symmetric decomposition of the validation minus holdout paired MSE gap.

    Shared-cell rates use each chart's own samples. Report one-sided cells
    separately because their missing rate on the other chart is unknowable.
    """
    a, b = ({r["label"]: r for r in rows} for rows in (first, second))
    effect = dict(mix=0., within=0., holdout_only=0., validation_only=0.)
    overlap = 0.
    matched = {key: dict.fromkeys(MODELS, 0.) for key in CHARTS}
    cells = []
    for label in sorted(a.keys() | b.keys()):
        x, y = a.get(label), b.get(label)
        if x is None or y is None:
            key = "holdout_only" if y is None else "validation_only"
            change = -x["delta"] if y is None else y["delta"]
            effect[key] += change
            cells.append(dict(label=label, change=change, support=key))
            continue
        p, r = x["mass"], y["mass"]
        dx, dy = x["delta"] / p, y["delta"] / r
        mix, within = (r - p) * .5 * (dy + dx), (r + p) * .5 * (dy - dx)
        effect["mix"] += mix
        effect["within"] += within
        common = min(p, r)
        overlap += common
        for key, row in zip(CHARTS, (x, y), strict=True):
            for name in MODELS:
                matched[key][name] += common * row["conditional"][name]
        cells.append(dict(label=label, change=mix + within, mix=mix, within=within, support="both"))
    for row in matched.values():
        for name in MODELS:
            row[name] = row[name] / overlap if overlap else None
        row["percent"] = 100. * (row["b25"] / row["a02"] - 1.) if row["a02"] else None
    change = sum(row["delta"] for row in second) - sum(row["delta"] for row in first)
    if not np.isclose(sum(effect.values()), change, rtol=1.e-9, atol=1.e-10):
        raise ValueError("Chart decomposition failed to recover the raw gap shift")
    return dict(change=change, effects=effect, overlap=overlap, matched=matched,
                cells=sorted(cells, key=lambda r: -abs(r["change"])))


def _check(actual, expected):
    if not np.isclose(actual, expected, rtol=1.e-7, atol=1.e-9):
        raise ValueError(f"Frozen replay mismatch ({actual} versus {expected})")


def replay(fits, inputs):
    summaries, trials = {}, {}
    for key in MODELS:
        design, _, record = fits[key]
        starts = b25_a02.starts("xyz") if key == "a02" else b25_fit.starts(design, "xyz")
        trials[key] = []
        for (_, i, unit), saved in zip(starts, record["trials"], strict=True):
            if (saved["start"] != i or saved["iterations"] > b25_fit.BUDGET[1]
                    or not np.allclose(saved["initial_unit"], unit, atol=1.e-12, rtol=0.)):
                raise ValueError("Changed open start or budget")
            _check(saved["objective"], saved["loss"] + saved["penalty_cost"])
            trials[key].append({k: saved[k] for k in ("start", "iterations", "stop", "objective", "penalty_cost")})

    for split, (source, graded, weights, _) in zip(CHARTS, inputs, strict=True):
        scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
        target = chart_fit.target_coordinates(graded, "xyz")
        partition = source.holdout if split == "holdout" else np.ones(len(scene), bool)
        predictions = {}
        for key in MODELS:
            design, _, record = fits[key]
            engine = f9_model if key == "a02" else b25_model
            for row, saved in zip(trials[key], record["trials"], strict=True):
                unit = saved["best_unit"]
                theta = b25_a02.settings(unit, "xyz") if key == "a02" else b25_replay.settings(design, "xyz", unit)
                predicted = np.asarray(engine.render(theta, scene, mode="xyz", design=design)[1])
                loss = np.sum((predicted - target)**2, axis=1)
                if not np.isfinite(loss).all():
                    raise ValueError("Nonfinite native open replay")
                row[split] = float(np.average(loss[partition], weights=weights[partition]))
                row["uniform_" + split] = float(loss[partition].mean())
                if split == "holdout":
                    row["fit"] = float(np.average(loss[~partition], weights=weights[~partition]))
                    _check(row["fit"], saved["loss"])
                    _check(row["holdout"], saved["holdout"])
                if row["start"] == record["start"]:
                    predictions[key] = predicted
                    _check(row[split], record[split])
                    _check(row["uniform_" + split], record["uniform_" + split])
        if len(predictions) != len(MODELS):
            raise ValueError("Expected two non-reset native training winners")
        support = partition & (weights > 0.)
        a02 = fits["a02"][1]
        before = np.asarray(study.model.trace(a02, scene)[0])
        summaries[split] = breakdown(
            before[support], scene[support], source.region[support], source.regions, target[support],
            {name: coords[support] for name, coords in predictions.items()}, weights[support],
            np.flatnonzero(support), study.model.onset(a02),
        )
        for key in MODELS:
            _check(summaries[split]["total"][key], fits[key][2][split])
    return trials, summaries


def sensitivity(trials):
    """Omit the same initial exposure for both models and reselect by training objective alone."""
    comparisons = []
    for omit in (None, *range(len(trials["a02"]))):
        selected = [min((row for row in trials[key] if row["start"] != omit),
                        key=lambda r: r["objective"]) for key in MODELS]
        a, b = selected
        comparisons.append(dict(omitted=omit, a02=a["start"], b25=b["start"],
                                **{key: 100. * (b[key] / a[key] - 1.) for key in CHARTS}))
    return comparisons


def analyze(args, study_data, grade, validation_grade):
    index = study.GRADES.index(grade.stem)
    fits = study.frozen(study_data, grade.stem)
    inputs = (b22_fit.inputs(args.chart, grade, args.profile, "xyz", "photo", 256),
              b22_fit.inputs(args.validation_chart, validation_grade, args.profile, "xyz", "photo", 512))
    a, b = (item[3] for item in inputs)
    if (a != study_data["inputs"][index] or b != fits["a02"][2]["inputs"]
            or a["chart_sha256"] == b["chart_sha256"] or any(a[k] != b[k] for k in study.PROFILE_FIELDS)):
        raise ValueError("Changed support study charts or profile")
    trials, summaries = replay(fits, inputs)
    decomposition = {axis: decompose(*(summaries[key]["bins"][axis] for key in CHARTS))
                     for axis in ("joint", "joint_ap1")}
    return dict(grade=grade.stem, inputs=a, validation_inputs=b, trials=trials, sensitivity=sensitivity(trials),
                decomposition=decomposition, **summaries)


def _pp(row):
    return " | ".join(f"{row['parts'][key]:+.2f}" for key in PARTS)


def summary(report):
    yield "# B26 chart reversal and solver sensitivity"
    yield ""
    yield ("Frozen open XYZ grades with the 100-scene profile. Positive gaps favor A02_1000. "
           "Each gap is 100 × (B25 MSE / A02 MSE − 1). Components and bins contribute percentage "
           "points of that chart's full A02 MSE. Chroma measures radial error and hue measures "
           "the remaining angular error in the UCS opponent plane.")
    yield ""
    yield ("The 256 chart contributes its holdout and 512 contributes the whole independent chart. "
           "Both model errors use identical rows binned by A02 pre-saturation coordinates. "
           "AP1 sign refers to input RGB. Only positive photo weights contribute to the bins.")
    for grade in report["grades"]:
        yield ""
        yield "## " + grade["grade"]
        yield ""
        yield "| Chart | Samples | Effective | A02 MSE | B25 MSE | Gap % | Lightness | Chroma | Hue |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for key in CHARTS:
            row = grade[key]["total"]
            yield (f"| {key} | {row['count']} | {grade[key]['effective_samples']:.0f} | {row['a02']:.4f} | "
                   f"{row['b25']:.4f} | {row['percent']:+.2f} | {_pp(row)} |")
        yield ""
        yield "### Saved starts"
        yield ""
        yield ("Starts 0–3 use 0, +0.25, −0.35 and +0.5 exposure stops. Selection uses fit MSE plus penalty. "
               "The omitted-start cases reselect from the other three saved trials without refitting.")
        yield ""
        yield "| Model | Start | Steps | Stop | Fit | Penalty | Objective | Holdout | 512 |"
        yield "|---|---:|---:|---|---:|---:|---:|---:|---:|"
        for key, trials in grade["trials"].items():
            for row in trials:
                yield (f"| {key} | {row['start']} | {row['iterations']} | {row['stop']} | {row['fit']:.5f} | "
                       f"{row['penalty_cost']:.5f} | {row['objective']:.5f} | "
                       f"{row['holdout']:.5f} | {row['validation']:.5f} |")
        yield ""
        yield "| Omitted | A02 start | B25 start | Holdout gap % | 512 gap % |"
        yield "|---|---:|---:|---:|---:|"
        for row in grade["sensitivity"]:
            omitted = "None" if row["omitted"] is None else row["omitted"]
            yield (f"| {omitted} | {row['a02']} | {row['b25']} | {row['holdout']:+.2f} | "
                   f"{row['validation']:+.2f} |")
        yield ""
        yield "### Common support"
        yield ""
        yield ("Matched gaps reweight each chart to the normalized minimum of the two cell masses. "
               "The final four columns sum to the shift in raw B25 minus A02 MSE from holdout to 512. "
               "Mix multiplies each mass change by the mean conditional gap. Within multiplies each "
               "conditional gap change by the mean mass. Shared bins can still contain different colors.")
        yield ""
        yield "| Cells | Overlap % | Matched holdout % | Matched 512 % | Shift | Mix | Within | Lost | Added |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for key, result in grade["decomposition"].items():
            pair = [result["matched"][s]["percent"] for s in CHARTS]
            gaps = " | ".join("—" if gap is None else f"{gap:+.2f}" for gap in pair)
            effects = " | ".join(f"{value:+.4f}" for value in result["effects"].values())
            yield (f"| {key} | {100 * result['overlap']:.2f} | {gaps} | "
                   f"{result['change']:+.4f} | {effects} |")
        yield ""
        yield "Joint cells cross lightness, saturation and hue. Joint_ap1 also separates AP1 signs."
        for key in CHARTS:
            data = grade[key]
            yield ""
            yield "### " + key.capitalize()
            yield ""
            yield ("Marginal bins and the three largest joint contributions in each direction. "
                   "Each axis partitions the same samples.")
            yield ""
            yield "| Axis | Cell | Mass % | Gap pp | Lightness | Chroma | Hue |"
            yield "|---|---|---:|---:|---:|---:|---:|"
            for axis in ("region", "ap1", "tail", "saturation", "lightness", "hue", "joint_ap1"):
                rows = data["bins"][axis]
                if axis == "joint_ap1":
                    rows = [r for s in (1, -1) for r in sorted(
                        (r for r in rows if s * r["delta"] > 0.), key=lambda r: -abs(r["delta"]))[:3]]
                for row in rows:
                    yield (f"| {axis} | {row['label']} | {100 * row['mass']:.3f} | "
                           f"{row['percent']:+.2f} | {_pp(row)} |")
            yield ""
            yield "| Largest weighted changes | Flat pixel | Region | J_A | q | Hue ° | Gap pp |"
            yield "|---|---:|---|---:|---:|---:|---:|"
            for group in ("regressions", "improvements"):
                for row in data[group][:3]:
                    hue = "—" if row["hue"] is None else f"{row['hue']:.1f}"
                    yield (f"| {group} | {row['pixel']} | {row['region']} | {row['ja']:.2f} | "
                           f"{row['q']:.3f} | {hue} | {row['percent']:+.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "chart", "profile", "validation-chart", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("grade", "validation-grade"):
        parser.add_argument("--" + key, required=True, type=Path, action="append")
    args = parser.parse_args()
    if any(tuple(p.stem for p in paths) != study.GRADES for paths in (args.grade, args.validation_grade)):
        raise ValueError("Expected matched open grades on both charts")
    run.pin(0, 2)
    data = run.read(args.study)
    report = dict(budget=data["budget"], grades=[analyze(args, data, a, b)
                                                for a, b in zip(args.grade, args.validation_grade, strict=True)])
    run.save(args.output_dir, report)
    (args.output_dir / "summary.md").write_text("\n".join(summary(report)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
