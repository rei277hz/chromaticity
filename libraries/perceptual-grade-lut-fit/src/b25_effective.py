"""Replay frozen open grades and isolate A02's global saturation response."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_effective_metrics as metrics, b25_effective_model as model
from . import b25_fit, b25_model, b25_replay, b25_saturation_model as sat, chart_fit, f9_model, linear, stages
from .b25_saturation_fit import GRADES
from .b25_saturation_replay import LGG_LABELS, PROFILE_FIELDS


CONTROLS = ("saturation_contrast", "saturation_stops", "sqrt_chroma_compression_strength",
            "saturation_knee", "compression_slope", "color_follows_contrast")
LEVELS = (5., 20., 50., 80., 100., 150., 200.)
EDITS = ("contrast", "gain", "compression", "slope", "follow", "global")
_GLOBAL = jax.jit(sat.apply_saturation, static_argnames=("design",))


def frozen(study, name):
    """Validate the training-selected units before decoding any curves."""
    index = GRADES.index(name)
    if (study["baseline"] != b25_a02.LABEL or tuple(study["budget"]) != b25_fit.BUDGET
            or tuple(i["grade"] for i in study["inputs"]) != GRADES):
        raise ValueError("Expected the two open grades and matched four-start budget")
    a02, original, lgg = [study["models"][label] for label in LGG_LABELS]
    base = b25_model.Design.read(original["design"])
    candidate = sat.design_from(base, sat.LGG)
    fits = {}
    for key, record, design in (("a02", a02, model.DESIGN), ("b25", original, base), ("lgg", lgg, candidate)):
        info = study["inputs"][index]
        row = record["grades"][index]
        if (record["inputs"] != study["inputs"] or record["design"] != design.fields()
                or record["code"] != (b25_a02.CODE if key == "a02" else design.key)
                or tuple(record["budget"]) != b25_fit.BUDGET or row["grade"] != name or row["mode"] != "xyz"
                or info["photo_count"] != 100 or info["objective"] != "photo"
                or len(row["trials"]) != b25_fit.BUDGET[0] or row["inputs"] != a02["grades"][index]["inputs"]):
            raise ValueError("Mismatched frozen design, grade or inputs")
        if row["start"] is None:
            expected = design.origin.tolist()
        else:
            best = min(row["trials"], key=lambda trial: trial["objective"])
            if best["start"] != row["start"]:
                raise ValueError("Training winner changed")
            expected = best["best_unit"]
        if expected != row["unit"]:
            raise ValueError("Frozen controls changed")
        if key == "a02":
            theta = b25_a02.settings(row["unit"], "xyz")
        else:
            theta = b25_replay.settings(design, "xyz", row["unit"], engine=sat)
        fits[key] = (design, theta, row)
    return fits


def training_curve(before, after, weights, holdout):
    """No validation or target values enter the approximation."""
    train = (~holdout) & (weights > 0.)
    return model.project(model.saturation(before[train]), model.saturation(after[train]), weights[train])


def curves(fits, projection, onset):
    """Use identical input rays, with a fixed hue and positive signed lightness."""
    q = np.unique(np.r_[np.arange(1000) / 1000., onset])
    radius = stages.chroma_slope.SATURATION_AXIS_SCALE * q / np.sqrt((1. - q) * (1. + q))
    j = np.repeat(LEVELS, len(q))
    c = np.tile(radius, len(LEVELS)) * j
    points = np.column_stack((j, c, np.zeros_like(j)))
    theta = fits["a02"][1]
    contrast, saturated, compressed = map(np.asarray, model.global_stages(theta, points))
    outputs = dict(contrast=contrast, saturation=saturated, a02=compressed)
    for name in ("b25", "lgg"):
        d, vector, _ = fits[name]
        outputs[name] = np.asarray(_GLOBAL(vector, points, design=d))
    outputs["projected_fixed"] = model.substitute(points, compressed, projection, fixed_ja=True)
    samples = []
    for i, level in enumerate(LEVELS):
        index = slice(i * len(q), (i + 1) * len(q))
        series = {}
        for name, rows in outputs.items():
            segment = rows[index]
            y = model.saturation(segment)
            gain = np.divide(segment[:, 1], c[index], out=np.zeros_like(q), where=q != 0.)
            # A02, B25 and LGG are linear to first order at neutral. The
            # isotonic interpolant has an explicit first linear segment.
            if name == "projected_fixed":
                gain[0] = projection["output"][1] / projection["input"][1]
            elif name == "lgg":
                gain[0] = 2.**float(fits[name][1][sat.LIFT])
            else:
                controls = fits["b25" if name == "b25" else "a02"][1]
                scale = 1. if name == "contrast" else 2.**float(controls[sat.GAIN])
                gain[0] = scale / float(controls[sat.CONTRAST])
            series[name] = dict(output=y.tolist(), gain=gain.tolist(), derivative=np.gradient(y, q).tolist(),
                                delta_ja=(segment[:, 0] - level).tolist())
        samples.append(dict(ja=level, input=q.tolist(), series=series))
    return samples


def _rms(x, weight):
    return float(np.sqrt(np.average(x**2, weights=weight)))


def _effects(before, after, projected, without_follow, weight):
    x = model.saturation(before)
    y = model.saturation(after)
    return dict(rim_mass=float(np.average(before[:, 0] == 0., weights=weight)),
                compression_rms_ja=_rms(after[:, 0] - before[:, 0], weight),
                projection_rms_q=_rms(model.saturation(projected) - y, weight),
                follow_rms_q=_rms(model.saturation(without_follow) - x, weight),
                follow_rms_ja=_rms(without_follow[:, 0] - before[:, 0], weight))


def replay(fits, source, target, weights, projection=None):
    if source.size == 256 and projection is None:
        split, support = "holdout", source.holdout
    elif source.size == 512 and projection is not None:
        split, support = "validation", np.ones(len(source.pixels), bool)
    else:
        raise ValueError("The projection must be learned on 256 and frozen on 512")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    theta = fits["a02"][1]
    before, _, _, after = map(np.asarray, model.trace(theta, scene))
    if split == "holdout":
        projection = training_curve(before, after, weights, source.holdout)
    support = support & (weights > 0.)
    output = {}
    for name, (design, vector, _) in fits.items():
        engine = f9_model if name == "a02" else sat
        output[name] = np.asarray(engine.render(vector, scene, mode="xyz", design=design)[1])
    traced = np.asarray(model.finish(theta, after))
    if not np.allclose(traced, output["a02"], rtol=1.e-9, atol=1.e-8):
        raise ValueError("A02 stage trace differs from the native open evaluator")
    for edit in EDITS:
        vector = model.ablate(theta, edit)
        output["no_" + edit] = np.asarray(f9_model.render(vector, scene, mode="xyz", design=model.DESIGN)[1])
    no_follow = np.asarray(model.trace(model.ablate(theta, "follow"), scene)[0])
    projected = model.substitute(before, after, projection)
    for name, points in (("exact_fixed", model.substitute(before, after, fixed_ja=True)),
                         ("projected", projected),
                         ("projected_fixed", model.substitute(before, after, projection, fixed_ja=True))):
        output[name] = np.asarray(model.finish(theta, points))
    result = metrics.score(before[support], chart_fit.target_coordinates(target[support], "xyz"),
                           {key: value[support] for key, value in output.items()}, weights[support],
                           onset=model.onset(theta))
    for key, (_, _, row) in fits.items():
        if not np.isclose(result["total"][key]["mse"], row[split], rtol=1.e-7, atol=1.e-9):
            raise ValueError(f"Changed {key} {split} error")
    result["max_trace_error"] = float(np.max(np.abs(traced - output["a02"])))
    result["effects"] = _effects(before[support], after[support], projected[support], no_follow[support],
                                 weights[support])
    # Equivalent rays isolate the laws, but the two architectures can put
    # very different colors at the entrance of the global stage.
    q = model.saturation(before[support])
    result["native_coverage"] = {}
    diagnostic = "saturation_diagnostics" if split == "holdout" else "saturation_diagnostics_512"
    for name in ("b25", "lgg"):
        data = fits[name][2][diagnostic]
        if data["split"] != split:
            raise ValueError("Mismatched saturation input distribution")
        result["native_coverage"][name] = dict(bins=data["bins"], mass=data["photo_mass"])
    bins = result["native_coverage"]["b25"]["bins"]
    result["native_coverage"]["a02"] = dict(bins=bins, mass=np.histogram(
        q, bins=bins, weights=weights[support] / weights[support].sum())[0].tolist())
    return result, projection


def analyze(args):
    name = args.grade.stem
    run.pin(GRADES.index(name), len(GRADES))
    study = run.read(args.study)
    fits = frozen(study, name)
    _, theta, row = fits["a02"]
    a = b22_fit.inputs(args.chart, args.grade, args.profile, "xyz", "photo", 256)
    b = b22_fit.inputs(args.validation_chart, args.validation_grade, args.profile, "xyz", "photo", 512)
    if (a[3] != study["inputs"][GRADES.index(name)] or b[3] != row["inputs"]
            or a[3]["chart_sha256"] == b[3]["chart_sha256"] or any(a[3][k] != b[3][k] for k in PROFILE_FIELDS)):
        raise ValueError("Mismatched charts, grades or photo weights")
    controls = b25_a02.controls(theta, "xyz")["grade"]
    for key in CONTROLS:
        if not np.isclose(controls[key], row["controls"]["grade"][key], rtol=1.e-12, atol=1.e-12):
            raise ValueError("Unmatched A02 physical settings")
    onset = model.onset(theta)
    holdout, projection = replay(fits, *a[:3])
    validation, _ = replay(fits, *b[:3], projection=projection)
    winners = {k: dict(unit=r["unit"], start=r["start"], design=d.fields()) for k, (d, _, r) in fits.items()}
    return dict(grade=name, inputs=a[3], validation_inputs=b[3], winners=winners,
                controls={k: controls[k] for k in CONTROLS}, onset=onset, projection=projection,
                curves=curves(fits, projection, onset), holdout=holdout, validation=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "chart", "grade", "profile", "validation-chart", "validation-grade", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    run.save(args.output_dir, analyze(args))


if __name__ == "__main__":
    main()
