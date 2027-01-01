"""Read and replay one rounded JMh layout from landmarks and physical slider values."""
from copy import deepcopy
from functools import partial
from math import log2
from pathlib import Path
import re

import jax
import numpy as np

from . import linear, ok_jmh, ok_model, pg01_matrix, pg01_model as pg, pg01_spec as spec


FORMAT = "pg01-jmh-frozen-v1"
METRICS = ("cam", "oklch", "oklch-plus")
SPLITS = ("holdout", "validation")
# The file format spells out the layout order so the reader needs no placement code.
NAMES = ("Tone Low Midtones", "Tone Midtones", "Tone Highlights", "Toning Shadows",
         "Toning Low Midtones", "Toning Midtones", "Toning Highlights", "Black endpoint",
         "Raw saturation pivot", "Regional low", "Regional lower bend", "Regional mid",
         "Regional upper bend", "Regional peak")


def record(model, inputs):
    """Discard search, optimizer, inverse and timing records from the deliverable."""
    fits = [dict(grade=f["grade"], mode=f["mode"], controls=dict(f["controls"]),
                 losses={s: dict(f["losses"][s]) for s in SPLITS}) for f in model["fits"]]
    candidate = dict(id=model["id"], name=model["name"], space=model["space"],
                     layout=list(model["layout"]), grid=dict(model["grid"]), fits=fits)
    data = dict(format=FORMAT, model=candidate, inputs=deepcopy(inputs), view=pg.VIEW,
                metrics=list(METRICS), calibration=ok_jmh.calibration())
    load(data)
    return data


def _design(model):
    if model["space"] != "jmh" or not re.fullmatch(r"round-[0-9]+", model["id"]):
        raise ValueError("Expected a rounded JMh model")
    d = ok_model.design("jmh", model["layout"])
    if set(model["grid"]) != set(NAMES):
        raise ValueError("Expected all fourteen rounded JMh grid positions")
    grid = np.array([model["grid"][name] for name in NAMES], dtype=float)
    ev = [0, 1, 3, 4, 5]
    peaks = [2, 6, 13]
    if (not np.allclose(grid[peaks], log2(1000. / spec.REFERENCE), atol=1.e-12, rtol=0.)
            or any(x != log2(.18) and x * 8. != round(x * 8.) for x in grid[ev])):
        raise ValueError("Expected 1,000-nit peaks and rounded neutral stops")
    ticks = grid[7:13] / [2.5, .005, .0125, .0125, .0125, .0125]
    if (not np.allclose(ticks, np.rint(ticks), atol=1.e-10, rtol=0.) or grid[9] <= 0.
            or np.any(np.diff(np.r_[grid[9:13], 1.]) <= np.array([.05, .05, .1, .1]) + 1.e-12)):
        raise ValueError("Expected rounded JMh settings with interior regional widths")
    grid[ev + peaks] = ok_model.neutral(spec.REFERENCE * np.exp2(grid[ev + peaks]), "jmh")
    if not np.allclose(grid, d.layout, atol=1.e-10, rtol=0.):
        raise ValueError("JMh grid and native layout disagree")
    return d


def load(data):
    """Reconstruct the design and named physical looks without the fit or search records."""
    if (not isinstance(data, dict) or data.get("format") != FORMAT or data["view"] != pg.VIEW
            or data["calibration"] != ok_jmh.calibration() or tuple(data["metrics"]) != METRICS):
        raise ValueError("Unrecognized frozen JMh calibration, view or metrics")
    model, inputs = data["model"], data["inputs"]
    d = _design(model)
    fits = model["fits"]
    if (len(fits) != 9 or len(inputs) != 9 or {f["grade"] for f in fits} != inputs.keys()
            or sorted(f["mode"] for f in fits) != ["aces"] * 7 + ["xyz"] * 2):
        raise ValueError("Expected two open and seven display grades")
    controls = {}
    for fit in fits:
        grade, mode = fit["grade"], fit["mode"]
        origin = inputs[grade]
        primary, external = origin["training"], origin["validation"]
        if (not grade or Path(grade).name != grade or primary["chart_sha256"] == external["chart_sha256"]
                or any(info["grade"] != grade or info["mode"] != mode or info["objective"] != "photo"
                       or info["photo_count"] != 100 for info in (primary, external))
                or any(primary[key] != external[key] for key in ("corpus_sha256", "weights_sha256", "recipe"))):
            raise ValueError(f"Unmatched chart inputs for {grade}")
        mse = np.asarray(origin["mse"])
        if mse.shape != (3,) or not np.isfinite(mse).all() or min(mse) <= 0.:
            raise ValueError(f"Invalid training scales for {grade}")
        values = dict(fit["controls"])
        expected = spec.GRADE_NAMES if mode == "xyz" else spec.CONTROL_NAMES
        if set(values) != set(expected):
            raise ValueError(f"Expected {len(expected)} physical controls for {grade}")
        theta = ok_model.parameters(d, values)
        if not pg01_matrix.contains(theta[:9]) or not pg01_matrix.safe(pg01_matrix.matrix_from_values(theta[:9])):
            raise ValueError(f"Invalid Linear matrix for {grade}")
        controls[grade] = values
    return d, controls


@partial(jax.jit, static_argnames=("design", "mode"))
def _predict(theta, scene, *, design, mode):
    from . import ok_train

    result = ok_model.grade(theta, scene, design=design, display=mode == "aces")
    return ok_train.features(ok_train.viewed(result, mode))


def verify(data, chart, validation, profile, primary_grades, validation_grades):
    """Replay the 256 holdout and full 512 chart with the original photographic masks."""
    from . import b22_fit, ok_train

    d, controls = load(data)
    if METRICS != ok_train.METRICS:
        raise ValueError("Study metric order changed")
    charts = (("training", chart, primary_grades, 256), ("validation", validation, validation_grades, 512))
    results = {}
    for fit in data["model"]["fits"]:
        grade, mode = fit["grade"], fit["mode"]
        theta = ok_model.parameters(d, controls[grade])
        origin = data["inputs"][grade]
        scores = results[grade] = {}
        for key, path, folder, size in charts:
            destination = Path(folder) / (grade + ".exr")
            source, target, mass, info = b22_fit.inputs(path, destination, profile, mode, "photo", size)
            if info != origin[key]:
                raise ValueError(f"Changed {grade} {key} chart, look or photographic profile")
            scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
            keep = mass > 0.
            if key == "training":
                train = keep & ~source.holdout
                reference = ok_train.viewed(jax.device_put(scene[train]), mode)
                mse = ok_train.normalization(reference, target[train], mass[train])
                if not np.allclose(mse, origin["mse"], rtol=1.e-9, atol=0.):
                    raise ValueError(f"Changed training scales for {grade}")
                keep &= source.holdout
            split = "holdout" if key == "training" else "validation"
            # Render the complete chart to reuse the same two shapes across the nine looks.
            prediction = _predict(theta, scene, design=d, mode=mode)
            residual = np.asarray(prediction - ok_train.features(target))[keep].reshape(-1, 3, 3)
            loss = np.average(np.sum(residual**2, axis=-1), axis=0, weights=mass[keep]) / origin["mse"]
            values = dict(zip(METRICS, loss.tolist(), strict=True), mix=float(loss.mean()))
            if not np.isfinite(loss).all() or any(
                    not np.isclose(v, fit["losses"][split][k], rtol=1.e-6, atol=1.e-9) for k, v in values.items()):
                raise ValueError(f"Frozen JMh replay mismatch for {grade} / {split}")
            scores[split] = values
    return results
