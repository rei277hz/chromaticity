"""B09. Check the travel of every fitted slider in its own stage and on retained pixels."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_knots, alt_output, alt_tone, b02_color, b06_audit as prior, b06_model
from . import b07_audit as shadow, b08_audit as regional, b08_model, b09_model as model
from . import control_appearance as app, control_model, f9_model, linear, stages, tone


_NITS = tone.INPUT_WHITE_NITS * np.exp2(np.linspace(-20., 0., 321))
_HALF = 16
_SAMPLE = 256
_BLOCK = 2048
_EPS = 1.e-12


def _edit(design, z, i, value):
    """Keep the other physical controls fixed, including white y when editing x."""
    if i != 1:
        return model.edit(design, z, i, value)

    def limits(x):
        return (np.max(linear._LOW_LINES @ [x, 1.]), np.min(linear._HIGH_LINES @ [x, 1.]))

    width = linear._X_MAX - linear._X_MIN
    lo, hi = limits(linear._X_MIN + z[1] * width)
    y = lo + z[2] * (hi - lo)
    a, b, c = linear._PLANES.T
    bound = -(b * y + c) / np.where(a != 0., a, 1.)
    x = np.clip(linear._X_MIN + value * width, np.max(bound[a > 0.]), np.min(bound[a < 0.]))
    lo, hi = limits(x)
    result = z.copy()
    result[1] = np.clip((x - linear._X_MIN) / width, 0., 1.)
    result[2] = np.clip((y - lo) / (hi - lo), 0., 1.) if hi > lo else 0.
    return result


def _old_side(design, i, z, row):
    """Compare only widened axes with their S3 physical boundaries."""
    if not isinstance(design, model.Design):
        # Neither the original S3 nor Peak widens a physical stop.
        return None
    if hasattr(design, "prior_side") and i in (app.SLOPE, f9_model._PROTECTION):
        return design.prior_side(i, z)
    if i == 9:
        if design.source_floor < tone.LOWER[0] and z[i] <= design.shadow_unit(tone.LOWER[0]) + prior._EXACT:
            return "low"
    elif i in design.regional_indices:
        widened = design.authority[design.regional_indices.index(i)] > .9
        if widened and abs(row["midpoint"]) >= .225 * (1. - 2. * prior._EXACT):
            return "low" if row["midpoint"] < 0. else "high"
    elif i == app.SLOPE:
        knee = .95 * z[app.KNEE]
        old = stages.chroma_slope.slope_limit(knee)
        if b06_model.density_limit(design, knee) > old and abs(row["value"]) >= old * (1. - 2. * prior._EXACT):
            return "low" if row["value"] < 0. else "high"
    elif i != alt_tone.FIT and (i != app.CONTRAST or design.global_id == "base"):
        scale, offset = design.base.transform
        if i < len(scale):
            old = scale[i] * z[i] + offset[i]
            if offset[i] < 0. and old <= prior._EXACT:
                return "low"
            if scale[i] + offset[i] > 1. and old >= 1. - prior._EXACT:
                return "high"
    return None


def _token(scope, i):
    if i in (app.KNEE, app.STRENGTH, app.SLOPE):
        return "C"
    if scope == "tone":
        return "B" if i == alt_black.LEVEL else "T"
    if scope == "appearance":
        return "S"
    if scope == "warp":
        return "E" if i in f9_model._ANCHORS[:, 0] or i == f9_model._PROTECTION else "X"
    return {"linear": "L", "toning": "N", "output": "O"}[scope]


def _probes(token, knots):
    """Exercise a full stage, including regions a specific chart may never enter."""
    if token == "L":
        return jnp.array(np.indices((5, 5, 5)).reshape(3, -1).T / 4.)
    if token == "O":
        channel = jnp.linspace(-2., 1., 385)
        points = jnp.stack((channel, jnp.ones_like(channel), jnp.full_like(channel, .5)), axis=1)
        return jnp.concatenate([jnp.roll(points, j, axis=1) for j in range(3)])
    if token in ("X", "E"):
        h = jnp.arange(96) * (2. * jnp.pi / 96.)
        ab = jnp.stack((jnp.cos(h), jnp.sin(h)), axis=1)
        return 50. * jnp.concatenate([jnp.column_stack((jnp.ones(len(h)), c * ab)) for c in (.05, .5, 2.)])
    if token in ("C", "S"):
        c = stages._decode_saturation(jnp.linspace(.001, .999, 193))
        rays = jnp.stack((jnp.ones_like(c), c, jnp.zeros_like(c)), axis=1)
        return jnp.concatenate([j * rays for j in (5., 50., 100.)])
    if token == "T":
        j = 100. * tone._neutral_j(tone.INPUT_WHITE_NITS * jnp.exp2(jnp.linspace(-20., 8., 449)))
    elif token == "B":
        j = jnp.asarray(prior._BLACK) * knots[3][0]
    else:
        j = jnp.linspace(0., 1.2 * knots[1][-1], 257)
    return jnp.stack((j, jnp.zeros_like(j), jnp.zeros_like(j)), axis=1)


def _energy(evaluate, values):
    def path(thetas):
        change = jnp.diff(jax.vmap(evaluate)(thetas), axis=0)
        return jnp.sum(change**2, axis=(1, 2))
    return jax.lax.map(path, values)


@partial(jax.jit, static_argnums=(0, 1))
def _stage(design, token, values):
    knots = alt_order_knots.knots(design.locations)
    points = _probes(token, knots)

    def evaluate(theta):
        effective = model.settings(theta, knots, design)
        if token == "L":
            return control_model.enter(effective, points)
        if token == "O":
            return alt_output.compress(design.output, effective, points)
        if token == "C" and getattr(design, "node_output", False):
            moved = design.finish_chart(effective, points, knots)
        else:
            moved = model.advance(token, effective, points, knots, design)
        # Match the B06 observables. Raw chroma diverges at the diagram rim
        # and would give the outermost ray disproportionate influence.
        if token == "S":
            return b02_color.saturation(moved)[:, None]
        if token == "C":
            return moved[:, :2] / points[:, :2]
        return moved

    return _energy(evaluate, values) / len(points)


@partial(jax.jit, static_argnums=(0, 1))
def _chart(design, mode, values, pixels, count):
    live = (jnp.arange(len(pixels)) < count)[:, None]

    def evaluate(theta):
        result = model.render(theta, pixels, mode=mode, design=design)[1]
        return jnp.where(live, result, 0.)

    return _energy(evaluate, values)


def _travel(energy):
    """Fraction of the integrated RMS path below and above the exact fitted setting."""
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite B09 control sweep")
    lengths = np.sqrt(energy).reshape(2, _HALF).sum(axis=1)
    return (lengths / lengths.sum()).tolist() if lengths.sum() > _EPS else [0., 0.]


def _full_chart(design, mode, values, pixels):
    # Sum per-step squared distances before taking roots. Mask padding
    # to keep the same executable for different retained row counts.
    energy = np.zeros(2 * _HALF)
    for start in range(0, len(pixels), _BLOCK):
        block = pixels[start:start + _BLOCK]
        padded = np.pad(block, ((0, _BLOCK - len(block)), (0, 0)), mode="edge")
        energy += np.asarray(_chart(design, mode, values[None], padded, len(block)))[0]
    return _travel(energy / len(pixels))


def _sweeps(design, mode, z, records, pixels, *, confirmation):
    """Use 16 feasible edits per side plus the fitted setting, independently per control."""
    names = design.names()
    ids = np.flatnonzero(design.mask(mode))
    units = []
    grouped = {}
    for j, i in enumerate(ids):
        row = records[names[i]]
        down, up = row["travel"]
        shifts = np.r_[np.linspace(-down, 0., _HALF + 1), np.linspace(0., up, _HALF + 1)[1:]]
        units.append([prior._move(design, z, i, step, edit=_edit) if step else z for step in shifts])
        if "stage_travel" not in row:
            grouped.setdefault(_token(row["scope"], i), []).append(j)
    batch = np.asarray(units)
    decoded = prior._decode(design, mode, batch.reshape(-1, len(z)), model=model)
    values = np.asarray(decoded).reshape(batch.shape)
    for token, group in grouped.items():
        energy = np.asarray(_stage(design, token, values[group]))
        for j, e in zip(group, energy, strict=True):
            records[names[ids[j]]]["stage_travel"] = _travel(e)
    sample = pixels[np.linspace(0, len(pixels) - 1, min(len(pixels), _SAMPLE), dtype=int)]
    chart = np.asarray(_chart(design, mode, values, sample, len(sample))) / len(sample)
    for j, i in enumerate(ids):
        row = records[names[i]]
        travel = _travel(chart[j])
        old = row["old_side"]
        # Confirmation verifies passing crossings too, including a marginal
        # pass on a sparse sample that misses a portion of the old range.
        check = old is not None and (confirmation or travel[int(old == "high")] < prior._STEP)
        # A small sample may simply miss all pixels within a control's support.
        # Never charge such a sample as a lost direction without confirming it.
        if (check or min(travel) <= _EPS) and len(sample) < len(pixels) and not (
                row["exact"] or row["constrained"] or row["status"] == "inactive"):
            travel = _full_chart(design, mode, values[j], pixels)
            row["chart_rows"] = len(pixels)
        else:
            row["chart_rows"] = len(sample)
        row.update(chart_travel=travel, chart_missing=not any(travel))


def _classify(row):
    """Keep simple proximity separate from hard stops and depleted earlier limits."""
    active = row["status"] not in ("inactive", "neutral")
    stage = row.get("stage_travel")
    chart = row.get("chart_travel")
    if stage is not None:
        effective = stage if row.get("chart_missing", True) else np.minimum(stage, chart).tolist()
        row.update(effective_travel=effective, effective_near=min(effective) <= prior._STEP + _EPS)
    row["near"] = row["nominal_near"] or row.get("effective_near", False)
    side = row["old_side"]
    row["old_limit"] = side is not None
    row["old_exhausted"] = False
    if active and side is not None:
        k = int(side == "high")
        row["old_exhausted"] = any(pair is not None and pair[k] < prior._STEP - _EPS
                                   for pair in (row["travel"], stage, chart))
    dead = stage is not None and min(row["effective_travel"]) <= _EPS
    row["blocked"] = active and not row["exact"] and (row["constrained"] or dead)
    row["problematic"] = active and (row["exact"] or row["blocked"] or row["old_exhausted"])
    if active:
        row["status"] = ("exact" if row["exact"] else "near" if row["near"] else
                         "old_limit" if row["old_limit"] else "interior")


def _bypassed(design, i, z):
    """Controls with no active effect in the current stage, even off-chart."""
    if i == f9_model._PROTECTION:
        return np.all(z[f9_model._ANCHORS[:, 0]] == .5)
    if i == f9_model._LIMIT:
        return model.hard_clip(design, z)
    return False


def _records(design, units, modes, *, pixels, confirmation):
    backend = model if isinstance(design, model.Design) else b08_model
    groups = list(regional._records(design, units, modes, model=backend, edit=_edit))
    masks = np.array([design.mask(m) for m in modes])
    wide = np.asarray(shadow._sweep(design, units, masks, model=model, nits=_NITS))
    names = design.names()
    for index, (z, records) in enumerate(zip(units, groups, strict=True)):
        for i, curves in zip(design.shadow_indices, wide[index], strict=True):
            row = records[names[i]]
            row["legacy_sweep"] = {k: row[k] for k in ("strength", "path", "effective_travel", "effective_near")}
            row.update(shadow._travel(row["unit"], curves))
        for i in np.flatnonzero(masks[index]):
            row = records[names[i]]
            if getattr(design, "node_output", False) and i in (app.STRENGTH, app.KNEE, app.SLOPE):
                row["scope"] = "output"
            if _bypassed(design, i, z):
                row["status"] = "inactive"
            row.update(old_side=_old_side(design, i, z, row),
                       nominal_near=min(row["travel"]) <= prior._STEP + _EPS)
            if "effective_travel" in row:
                row["stage_travel"] = row["effective_travel"]
        if index == 0:
            _sweeps(design, modes[0], z, records, pixels, confirmation=confirmation)
        for row in records.values():
            _classify(row)
    for name, row in groups[0].items():
        row["repeat"] = shadow._repeated([s[name] for s in groups[2:]
                                          if s[name]["status"] not in ("inactive", "neutral")])
    return groups


def audit(design, backend, mode, fit, scene, target, keep, weights, train):
    confirm = len(fit["starts"]) == 4 or getattr(design, "node_output", False)
    records = partial(_records, pixels=scene[keep], confirmation=confirm)
    return shadow.audit(design, backend, mode, fit, scene, target, keep, weights, train,
                        model=model, records=records, intent=regional._intent,
                        pairs=design.regional_indices, allowed_starts=(2, 4), edit=_edit)


scores = partial(regional.scores, audit=audit)
summary = regional.summary
