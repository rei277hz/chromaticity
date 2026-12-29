"""Check the frozen B26 open winner on the same error strata as native B25."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_effective, b25_model, b25_replay
from . import b26_fit, b26_model, b26_support as support, chart_fit, f9_model, linear


def select(selection):
    if not selection["next"]:
        if selection["winner"] is not None:
            raise ValueError("Winner has no selected placement")
        return None
    entry, = selection["next"]
    design = b26_fit.design(entry)
    model, = (r for r in selection["models"] if r["name"] == selection["winner"])
    if (model["name"] != entry["label"] or model["design"] != design.fields()
            or model["inputs"] != entry["inputs"] or set(model["grades"]) != set(b25_effective.GRADES)):
        raise ValueError("Winner and placement disagree")
    return design, model


def _pair(old, new):
    # The second slot in the shared two-model scorer represents the challenger.
    def delta(row):
        return dict(mse=row["b25"], percent=row["percent"], parts=row["parts"])

    return dict(label=old["label"], mass=old["mass"], count=old["count"], a02=old["a02"],
                b25=delta(old), winner=delta(new))


def compare(before, scene, target, predictions, weights, onset):
    """The original A02 input determines each bin for both comparisons."""
    q = support.metrics.saturation(before)
    j = before[:, 0]
    h = np.degrees(np.arctan2(before[:, 2], before[:, 1])) % 360.
    positive = scene.min(axis=1) >= 0.
    yellow = positive & (q > 0.) & (h >= 60.) & (h < 120.)
    masks = {
        "All": np.ones(len(j), dtype=bool),
        "AP1 nonnegative": positive,
        "AP1 negative channel": ~positive,
        "AP1 nonnegative yellow": yellow,
        "AP1 nonnegative yellow · J_A 50–80": yellow & (j >= 50.) & (j < 80.),
        "AP1 negative channel · J_A <25 · q ≥0.7": ~positive & (j < 25.) & (q >= .7),
    }
    labels, index = next((labels, ids) for axis, labels, ids in support.metrics._axes(q, j, h, onset)
                         if axis == "joint")
    names = [f"J_A {a} · q {b} · {c} · AP1 {sign}" for a, b, c in labels
             for sign in ("nonnegative", "negative channel")]
    weights = weights / weights.sum()
    errors = {k: support.components(v, target) * weights[:, None] for k, v in predictions.items()}
    baseline = float(errors["a02"].sum())
    if not 0. < baseline < np.inf or not all(np.isfinite(v).all() for v in errors.values()):
        raise ValueError("Invalid error contributions")
    focus, bins = [], []
    for key in ("b25", "winner"):
        paired = np.column_stack((errors["a02"], errors[key]))
        focus.append([support._record(name, weights[keep].sum(), keep.sum(),
                                      paired[keep].sum(axis=0).reshape(2, 3), baseline)
                      for name, keep in masks.items() if keep.any()])
        bins.append(support._partition(names, 2 * index + ~positive, weights, paired, baseline))
    joint = [_pair(x, y) for x, y in zip(*bins, strict=True)]
    highlight = {}
    for title, key, sign in (("Old losses", "b25", 1), ("Old gains", "b25", -1),
                             ("Winner losses", "winner", 1), ("New losses", "winner", 1)):
        rows = [r for r in joint if sign * r[key]["percent"] > 0.
                and (title != "New losses" or r["b25"]["percent"] <= 0.)]
        for r in sorted(rows, key=lambda x: -sign * x[key]["percent"])[:3]:
            highlight.setdefault(r["label"], []).append(title)
    return dict(focus=[_pair(x, y) for x, y in zip(*focus, strict=True)], joint_ap1=joint, highlight=highlight)


def protection(points, endpoints, mass):
    """Compare RMS UCS change available on each side of Neutral Protection."""
    w = mass / mass.sum()
    distance = np.sqrt(np.sum(w * np.sum((endpoints - points)**2, axis=-1), axis=1))
    if distance.shape != (2,) or not np.all(np.isfinite(distance)):
        raise ValueError("Invalid Warp response")
    shares = distance / distance.sum() if distance.sum() > 0. else np.zeros(2)
    return dict(rms=distance.tolist(), shares=shares.tolist())


def replay(data, fits):
    source, graded, weights, _ = data
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    target = chart_fit.target_coordinates(graded, "xyz")
    a02 = fits["a02"][1]
    before = np.asarray(b25_effective.model.trace(a02, scene)[0])
    predictions = {}
    for key, engine in (("a02", f9_model), ("b25", b25_model), ("winner", b26_model)):
        d, theta, _ = fits[key]
        predictions[key] = np.asarray(engine.render(theta, scene, mode="xyz", design=d)[1])
    winner, theta, _ = fits["winner"]
    ends = [theta.at[b26_model.PROTECT].set(winner.protect(u)) for u in (0., 1.)]
    endpoints = np.stack([b26_model.render(t, scene, mode="xyz", design=winner)[1] for t in ends])
    parts = ({"validation": np.ones(len(scene), dtype=bool)} if source.size == 512
             else dict(zip(("fit", "holdout"), source.halves(), strict=True)))
    result = {}
    for split, mask in parts.items():
        keep = mask & (weights > 0.)
        rows = compare(before[keep], scene[keep], target[keep], {k: v[keep] for k, v in predictions.items()},
                       weights[keep], b25_effective.model.onset(a02))
        total = rows["focus"][0]
        rows["protection"] = protection(predictions["winner"][keep], endpoints[:, keep], weights[keep])
        for key, points in predictions.items():
            raw = fits[key][2]
            support._check(total[key] if key == "a02" else total[key]["mse"], raw[split])
            support._check(np.mean(np.sum((points[mask] - target[mask])**2, axis=1)), raw["uniform_" + split])
        result[split] = rows
    return result


def evaluate(args):
    chosen = select(run.read(args.selection))
    if chosen is None:
        return dict(skipped=True, winner=None, baseline=b25_a02.LABEL)
    run.pin(0, 2)
    d, model = chosen
    study = run.read(args.study)
    if model["inputs"] != study["inputs"]:
        raise ValueError("Unmatched winner and A02 fitting inputs")
    grades = {}
    for (grade, external), info in zip(args.input, study["inputs"], strict=True):
        name = info["grade"]
        fits = b25_effective.frozen(study, name)
        row = model["grades"][name]
        a = b22_fit.inputs(args.chart, grade, args.profile, "xyz", "photo", 256)
        b = b22_fit.inputs(args.validation_chart, external, args.profile, "xyz", "photo", 512)
        if (a[3] != info or b[3] != row["inputs"] or b[3] != fits["a02"][2]["inputs"]
                or info["chart_sha256"] == b[3]["chart_sha256"] or row["grade"] != name):
            raise ValueError("Changed B26 replay charts or grade")
        fits["winner"] = d, b25_replay.settings(d, "xyz", row["unit"], engine=b26_model), row
        grades[name] = dict(inputs=info, validation_inputs=b[3], splits=replay(a, fits) | replay(b, fits))
    return dict(skipped=False, winner=model["name"], baseline=b25_a02.LABEL, grades=grades)


def summary(report):
    yield "# B26 open winner residuals"
    yield ""
    if report["skipped"]:
        yield "Skipped because no open XYZ design qualified."
        return
    yield (f"Frozen **{report['winner']}** and original continuous B25 share the same A02_1000 baseline. "
           "Positive gaps increase photo-weighted UCS MSE. Each contribution is in percentage points of "
           "the full split's A02 MSE. J, C and hue measure lightness, radial chroma and angular error. "
           "A02 pre-saturation coordinates set all bins. Yellow spans 60° up to 120°. AP1 sign uses input RGB.")
    yield ""
    yield ("The focus rows overlap. The joint cells show the three largest B25 losses and gains, the "
           "winner's three largest losses and up to three new losses where B25 matched or beat A02. "
           "This checks the same evaluation charts used by the search.")
    yield ""
    yield "## Neutral Protection response"
    yield ""
    yield ("The chosen physical value can sit very close to the lower end on a linear slider. "
           "For each frozen grade these measurements move only Neutral Protection to 0.008 or 1.5. "
           "The last column gives the lower side's share of the two photo-weighted RMS changes in UCS. "
           "This is a diagnostic of the existing Warp control.")
    yield ""
    yield "| Grade | Chart | Lower RMS | Upper RMS | Lower share |"
    yield "|---|---|---:|---:|---:|"
    for name, grade in report["grades"].items():
        for split, data in grade["splits"].items():
            p = data["protection"]
            yield f'| {name} | {split} | {p["rms"][0]:.5f} | {p["rms"][1]:.5f} | {100*p["shares"][0]:.2f}% |'
    for name, grade in report["grades"].items():
        for split, data in grade["splits"].items():
            yield ""
            yield f"## {name} · {split}"
            yield ""
            yield "| Group | Cell | Mass % | B25 gap | Winner gap | J | C | Hue |"
            yield "|---|---|---:|---:|---:|---:|---:|---:|"
            joint = {r["label"]: r for r in data["joint_ap1"]}
            for row in [*data["focus"], *(joint[k] for k in data["highlight"])]:
                label = row["label"]
                group = ", ".join(data["highlight"].get(label, ["Focus"]))
                parts = " | ".join(f"{row['winner']['parts'][k]:+.2f}" for k in support.PARTS)
                yield (f"| {group} | {label} | {100 * row['mass']:.3f} | {row['b25']['percent']:+.2f} | "
                       f"{row['winner']['percent']:+.2f} | {parts} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "chart", "validation-chart", "profile", "study", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", type=Path, nargs=2, action="append", required=True)
    args = parser.parse_args()
    report = evaluate(args)
    run.save(args.output_dir, report)
    (args.output_dir / "summary.md").write_text("\n".join(summary(report)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
