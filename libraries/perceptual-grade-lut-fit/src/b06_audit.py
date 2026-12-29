"""B06. Inspect individual edits after freezing a grade, including compensating panels."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_knots, alt_tone, b02_color, b02_model, b04_replay
from . import b06_model, control_appearance as appearance, control_density, f9_model, full, stages, tone


SCOPES = ("tone", "appearance")
_EXACT = 1.e-6
_LOCAL = .005
_STEP = .05
_ROWS = 1024
_ROTATION = np.arange(full.WARP.start + 2, full.WARP.stop - 1, 5)


def _scope(index, scoped, size):
    if index in scoped:
        if index in (*b02_model._TONE[:5], alt_black.LEVEL, size - 1):
            return "tone"
        return "appearance"
    if index < 9:
        return "linear"
    if full.WARP.start <= index < full.WARP.stop:
        return "warp"
    if control_density.OUTPUT.start <= index < control_density.OUTPUT.stop:
        return "output"
    return "toning"


def _old_limit(design, i, value):
    """Keep the B05 boundary visible when moving the stop farther away."""
    if i == alt_tone.SHADOW and design.tone_id in ("sc4", "sc5", "sc6"):
        return value <= -3. + 6. * _EXACT
    if i == 11 and design.tone_id == "high40":
        return value >= 10000. * (tone.LOWER[2] / 10000.)**_EXACT
    if i == alt_black.LEVEL and design.black == "spline":
        return abs(value) >= design.locations[6] * (1. - np.sqrt(.1)) * (1. - _EXACT)
    if i in b02_model._COLOR[:2]:
        # Same displacement at the midpoint of the saturation axis. The
        # shape elsewhere can differ, particularly for the odds variants.
        if design.regional_id in ("odds2", "odds3"):
            g = np.exp2(value)
            return abs(g / (1. + g) - .5) >= .225 * (1. - 2. * _EXACT)
        if design.regional_id == "wide":
            return abs(value) >= .9 * (1. - 2. * _EXACT)
    return False


def _inactive(design, i, z, theta):
    if i in (appearance.KNEE, appearance.SLOPE):
        return z[appearance.STRENGTH] <= _EXACT
    if i == len(z) - 3 and design.appearance_id == "pivot":
        return abs(theta[appearance.CONTRAST] - 1.) <= _EXACT
    if control_density.OUTPUT.start <= i < f9_model._LIMIT:
        return z[f9_model._LIMIT] <= _EXACT
    return False


def _travel(design, z, *, edit=b06_model.edit, mode="xyz"):
    """Independent travel, keeping neighboring sliders fixed in physical units."""
    down, up = z.copy(), 1. - z
    for i in (1, 9, appearance.KNEE):
        if design.mask(mode)[i]:
            down[i] = max(0., z[i] - edit(design, z, i, 0.)[i])
            up[i] = max(0., edit(design, z, i, 1.)[i] - z[i])
    # Hue angles are cyclic. A distant endpoint might be admissible only
    # *after* crossing a neighbor, so stay in the connected feasible arc.
    rotations = design.warp_values(z)[2:-1:5]
    gaps = np.mod(60. + np.roll(rotations, -1) - rotations, 360.)
    margin = np.maximum(0., gaps - design.hue_gap - 1.e-10) / 360.
    down[_ROTATION] = np.minimum(down[_ROTATION], np.roll(margin, 1))
    up[_ROTATION] = np.minimum(up[_ROTATION], margin)
    return np.column_stack((down, up))


def _controls(design, mode, z, theta, *, edit=b06_model.edit):
    scoped, names = b06_model.controls(design, mode), design.names()
    travel = _travel(design, z, edit=edit, mode=mode)
    physical = f9_model.physical(theta, design)
    if hasattr(design, "slider_values"):
        physical = design.slider_values(physical)
    records = {}
    for i in np.flatnonzero(design.mask(mode)):
        distance = min(z[i], 1. - z[i])
        exact, near = bool(distance <= _EXACT), bool(distance <= _STEP + 1.e-12)
        old = bool(_old_limit(design, i, physical[i]))
        inactive = bool(_inactive(design, i, z, theta))
        # Zero lift, zero compression and the default display hard clip are
        # deliberate endpoints. A zero Knee still changes every colored pixel.
        neutral = exact and abs(z[i] - design.origin[i]) <= _EXACT
        status = ("inactive" if inactive else "neutral" if neutral else "exact" if exact else
                  "near" if near else "old_limit" if old else "interior")
        records[names[i]] = dict(
            scope=_scope(i, scoped, len(z)), unit=float(z[i]), value=float(physical[i]),
            exact=exact, near=near, old_limit=old, status=status, travel=travel[i].tolist(),
            constrained=bool(not exact and travel[i].min() <= _EXACT),
            problematic=bool((exact or old) and not neutral and not inactive))
    return records


def _move(design, z, i, step, *, edit=b06_model.edit):
    value = float(np.clip(z[i] + step, 0., 1.))
    if i in (1, 9, appearance.KNEE):
        return edit(design, z, i, value)
    result = z.copy()
    result[i] = value
    return result


@partial(jax.jit, static_argnums=(0, 1), static_argnames=("model",))
def _decode(design, mode, units, *, model=b06_model):
    mask = design.mask(mode)
    return jax.vmap(lambda z: model.decode(z, mask, design))(units)


def _cost(design, backend, mode, records, unit, scene, target, keep, weights, train, *,
          model=b06_model, edit=b06_model.edit):
    """Move 5% inward, without refitting, then score *all* retained chart rows."""
    units, edits = [unit], []
    for i, name in enumerate(design.names()):
        record = records.get(name)
        if record is None:
            continue
        record["inward"] = None
        if not (record["near"] or record["old_limit"] or record["problematic"]):
            continue
        side = int(unit[i] < .5)
        if record.get("old_side") is not None:
            side = int(record["old_side"] == "low")
        elif "old_side" in record and record["nominal_near"]:
            side = int(np.argmax(record["travel"]))
        elif record["problematic"] and record["constrained"]:
            side = int(np.argmax(record["travel"]))
        elif record.get("effective_near"):
            side = int(np.argmax(record["effective_travel"]))
        step = min(_STEP, record["travel"][side]) * (1. if side else -1.)
        if abs(step) <= 1.e-10:
            continue
        edits.append((record, step))
        units.append(_move(design, unit, i, step, edit=edit))

    # Preserve a fixed decode shape across grades with different hit counts.
    batch = np.tile(unit, (len(unit) + 1, 1))
    batch[:len(units)] = units
    values = np.asarray(_decode(design, mode, batch, model=model))
    for n in range(len(units)):
        y = np.asarray(backend.render(values[n], scene, mode=mode, design=design)[1])[keep]
        squared = np.sum((y - target)**2, axis=-1)
        loss = np.array([np.average(squared[mask], weights=weights[mask]) for mask in (train, ~train)])
        if not np.isfinite(loss).all():
            raise ValueError("Nonfinite B06 inward chart edit")
        if n == 0:
            base, original = loss, y
            continue
        record, step = edits[n - 1]
        train_pct, holdout_pct = 100. * (loss - base) / np.maximum(base, 1.e-15)
        record["inward"] = dict(step=float(step), train_pct=float(train_pct),
                                holdout_pct=float(holdout_pct),
                                rms=float(np.sqrt(np.mean(np.sum((y - original)**2, axis=-1)))))
    return dict(train=float(base[0]), holdout=float(base[1]))


@partial(jax.jit, static_argnums=(0, 1), static_argnames=("model",))
def _chart(design, mode, values, pixels, *, model=b06_model):
    def evaluate(theta):
        return model.render(theta, pixels, mode=mode, design=design)[1]
    return jax.lax.map(evaluate, values)


_INTERVALS = np.repeat(np.arange(5), 32)
_BLACK = np.linspace(-1.2, 1.2, 161)
_V = np.repeat((np.arange(64) + .5) / 64., 32)
_Q = np.tile((np.arange(32) + .5) / 32., 64)


@partial(jax.jit, static_argnums=0, static_argnames=("display",))
def _isolated(design, values, *, display=True):
    """Use the production forward stages on fixed Tone, signed Black and saturation rays."""
    knots = alt_order_knots.knots(design.locations)
    source = b02_model.prepare(values[0], knots, design)[0][0]
    edges = jnp.r_[source, 1.25 * source[-1]]
    t = (jnp.arange(32) + .5) / 32.
    brightness = (edges[:-1, None] + jnp.diff(edges)[:, None] * t).ravel()

    def neutral(j):
        return jnp.stack((j, jnp.zeros_like(j), jnp.zeros_like(j)), axis=1)

    tone_rows = neutral(brightness)
    black_rows = neutral(jnp.asarray(_BLACK) * knots[3][0])
    h = b02_color.height(jnp.asarray(_V), knots[0][-1])
    c = stages._decode_saturation(jnp.asarray(_Q))
    rays = jnp.stack((jnp.ones_like(c), c, jnp.zeros_like(c)), axis=1)
    regional = rays * tone.ray_gain(1., tone.HK * c, h, False)[:, None]
    colors = rays * h[:, None]

    def evaluate(theta):
        prepared = b02_model.prepare(theta, knots, design)
        settings = b02_model.settings(theta, knots, design)

        def stage(key, points):
            return b02_model.advance(key, settings, points, knots, design, prepared=prepared)

        # Regionals are conjugated by global saturation. Measure their
        # effect after undoing that conjugation, just as the guides do.
        if getattr(design, "node_output", False):
            compressed = design.finish_chart(settings, colors, knots) if display else colors
        else:
            compressed = stage("C", colors)
        return dict(tone=stage("T", tone_rows)[:, 0] / knots[0][-1],
                    black=stage("B", black_rows)[:, 0] / knots[3][0],
                    regional=b02_color.saturation(stage("S", stage("F", regional))),
                    saturation=b02_color.saturation(stage("S", colors)),
                    compression=compressed[:, 1] / colors[:, 1],
                    density=compressed[:, 0] / h)
    return jax.lax.map(evaluate, values)


def _intent(design, i, theta):
    """Expected support and direction when increasing the native control."""
    if i in (9, 10, 11):
        anchor = {9: 1, 10: 2, 11: 4}[i]
        return "tone", np.isin(_INTERVALS, (anchor - 1, anchor)), -1.
    if i == alt_black.LEVEL:
        return "black", np.abs(_BLACK) < 1., 1.
    if i in (alt_tone.SHADOW, alt_tone.FIT, len(theta) - 1):
        name = design.names()[i]
        anchor = dict(black_contrast=0, shadow_contrast=1, midtone_contrast=2,
                      white_contrast=3, peak_contrast=4)[name]
        return "tone", np.isin(_INTERVALS, (anchor - 1, anchor)), np.where(_INTERVALS < anchor, -1., 1.)
    if i in b02_model._COLOR[:2]:
        middle = design.saturation[2]
        return "regional", _V < middle if i == appearance.FOLLOW else _V > middle, 1.
    if i in (appearance.STRENGTH, appearance.KNEE, appearance.SLOPE):
        observable = "density" if i == appearance.SLOPE else "compression"
        return observable, _Q > theta[appearance.KNEE], 1. if i == appearance.KNEE else -1.
    pivot = theta[-3] if design.appearance_id == "pivot" else design.locations[10]
    all_colors = np.ones_like(_Q, dtype=bool)
    if i == len(theta) - 3:
        return "saturation", all_colors, np.sign(1. - theta[appearance.CONTRAST])
    if i == appearance.CONTRAST:
        law = getattr(design, "global_id", design.appearance_id)
        if law in ("gain-low", "dual"):
            return "saturation", _Q < pivot, 1.
        if law == "gain-high":
            return "saturation", _Q > pivot, 1.
        return "saturation", all_colors, np.sign(_Q - pivot)
    return "saturation", _Q > pivot if design.appearance_id == "dual" else all_colors, 1.


def _similarity(local, changes):
    """Cosine between a small edit and feasible 5% one-slider edits, with signs aligned."""
    norm = np.linalg.norm(local)
    if norm < 1.e-10:
        return 0.
    return float(np.mean([np.clip(local @ v / (norm * max(1.e-12, np.linalg.norm(v))), 0., 1.)
                          for v in changes]))


def _pairs(jac, delta):
    """Local overlap, and cancellation of the linearized displacements from reset."""
    gram = jac @ jac.T
    norms = np.sqrt(np.diag(gram))
    cosine = gram / np.maximum(1.e-16, np.outer(norms, norms))
    np.fill_diagonal(cosine, 0.)
    # The fraction of pairwise energy lost to opposing edits. Equal,
    # opposite vectors cancel fully; tiny antagonistic edits count little.
    dot = gram * np.outer(delta, delta)
    energy = np.diag(dot)
    cancellation = -2. * dot / np.maximum(1.e-16, energy[:, None] + energy[None, :])
    return np.clip(abs(cosine), 0., 1.), np.clip(cancellation, 0., 1.)


def _sensitivity(design, mode, z, pixels, *, model=b06_model, intent=_intent, pairs=(), edit=b06_model.edit):
    """Probe one short step for every slider and both directions for the focused panels."""
    active = np.flatnonzero(design.mask(mode))
    scoped = tuple(model.controls(design, mode))
    names, travel = design.names(), _travel(design, z, edit=edit, mode=mode)
    # Keep indices in a fixed order for one compiled batch across all grades.
    local = np.where(travel[:, 1] >= travel[:, 0], np.minimum(travel[:, 1], _LOCAL),
                     -np.minimum(travel[:, 0], _LOCAL))
    wide = np.minimum(travel, _STEP) * [-1., 1.]
    units = [z] + [_move(design, z, i, local[i], edit=edit) for i in active]
    units.extend(_move(design, z, i, step, edit=edit) for i in scoped for step in wide[i])
    values = np.asarray(_decode(design, mode, np.stack(units), model=model))
    lookup = {i: k + 1 for k, i in enumerate(active)}
    start = len(active) + 1
    chart = np.asarray(_chart(design, mode, values, pixels, model=model)).reshape(len(units), -1)
    isolated = jax.tree.map(np.asarray, _isolated(design, values, display=mode == "aces"))
    if not np.isfinite(chart).all() or not all(np.isfinite(a).all() for a in isolated.values()):
        raise ValueError("Nonfinite B06 edit sensitivity")
    denom = np.where(abs(local[active]) > 1.e-10, local[active], 1.)
    jac = (chart[1:start] - chart[:1]) / denom[:, None]
    overlap, cancellation = _pairs(jac, (z - design.origin)[active])

    def strongest(scores):
        k = int(scores.argmax())
        return dict(control=names[active[k]] if scores[k] > 1.e-10 else None, amount=float(scores[k]))

    result = {}
    for j, i in enumerate(active):
        result[names[i]] = dict(rms=.01 * float(np.linalg.norm(jac[j]) / np.sqrt(len(pixels))),
                                overlap=strongest(overlap[j]), cancellation=strongest(cancellation[j]))

    for k, i in enumerate(scoped):
        row = result[names[i]]
        if i in pairs:
            a = lookup[i] - 1
            row["pairs"] = {
                names[o]: dict(overlap=float(overlap[a, k]), cancellation=float(cancellation[a, k]))
                for k, o in enumerate(active) if o != i}
        key, support, sign = intent(design, i, values[0])
        data = isolated[key]
        step = local[i] if abs(local[i]) > 1.e-10 else 1.
        vec = (data[lookup[i]] - data[0]) / step
        changes, chart_changes = [], []
        for side, shift in enumerate(wide[i]):
            if abs(shift) <= 1.e-10:
                continue
            where = start + 2 * k + side
            changes.append((data[where] - data[0]) / shift)
            chart_changes.append((chart[where] - chart[0]) / shift)
        energy = vec**2
        inside = float(energy[support].sum())
        direct = float(energy[support & (sign * vec > 0.)].sum())
        row.update(isolated_rms=.01 * float(np.sqrt(np.mean(energy))),
                   directness=direct / inside if inside > 1.e-16 else 0.,
                   leakage=float(energy[~support].sum() / max(1.e-16, energy.sum())),
                   consistency=_similarity(vec, changes),
                   chart_consistency=_similarity(jac[lookup[i] - 1], chart_changes),
                   inactive=bool(_inactive(design, i, z, values[0])))
        row["predictability"] = (row["directness"] * (1. - row["leakage"]) *
                                 row["consistency"] * row["chart_consistency"])
    return result


def audit(design, backend, mode, fit, scene, target, keep, weights, train):
    """Review the frozen winner plus raw boundary counts for both independently optimized starts."""
    unit = np.asarray(fit["unit"])
    starts = sorted(fit["starts"], key=lambda s: s["start"])
    units = np.vstack([unit, *[s["best_unit"] for s in starts]])
    if not np.all((units >= 0.) & (units <= 1.)):
        raise ValueError("Expected feasible unit coordinates")
    thetas = np.asarray(_decode(design, mode, units))
    controls = _controls(design, mode, unit, thetas[0])
    alternates = [dict(start=s["start"], feasible=s["feasibility"]["passed"],
                       controls=_controls(design, mode, z, theta))
                  for s, z, theta in zip(starts, units[1:], thetas[1:], strict=True)]
    base = _cost(design, backend, mode, controls, unit, scene, target, keep, weights, train)
    if not np.isclose(base["train"], fit["loss"], atol=1.e-9, rtol=1.e-6):
        raise ValueError("B06 audit does not reproduce the frozen training score")
    # The chart is already shuffled. Keep sampling independent of residuals,
    # weights and candidate, using the same points at reset and after fitting.
    retained = np.flatnonzero(keep)
    rows = retained[np.linspace(0, len(retained) - 1, min(_ROWS, len(retained)), dtype=int)]
    for key, z in (("reset", design.origin), ("fitted", unit)):
        for name, data in _sensitivity(design, mode, z, scene[rows]).items():
            controls[name][key] = data
    return dict(controls=controls, starts=alternates, chart_rows=len(rows), base=base)


def scores(design, backend, mode, fit, scene, target, keep, weights, train):
    """Callback for b02_replay. The audit never changes the previously frozen winner."""
    args = design, backend, mode, fit, scene, target, keep, weights, train
    result = b04_replay._sensitivity_scores(*args)
    fit["audit"] = audit(*args)
    return result


def _counts(rows):
    return dict(total=len(rows), **{key: sum(int(r[key]) for r in rows)
                                    for key in ("exact", "near", "problematic", "old_limit", "constrained")},
                inactive=sum(r["status"] == "inactive" for r in rows),
                neutral=sum(r["status"] == "neutral" for r in rows))


def _group(audits):
    controls = {}
    scopes = {}
    for audit_row in audits:
        for name, row in audit_row["controls"].items():
            controls.setdefault(name, []).append(row)
            scopes.setdefault(row["scope"], []).append(row)
    grouped = {s: _counts(rows) for s, rows in scopes.items()}
    scoped = [row for s in SCOPES for row in scopes.get(s, ())]
    totals = _counts(scoped)
    transferred = sum(c["problematic"] for s, c in grouped.items() if s not in SCOPES)
    return dict(**totals, pressure=totals["problematic"] + transferred, transferred=transferred,
                by_scope=grouped, by_control={k: _counts(rows) for k, rows in controls.items()})


def summary(audits):
    """Count each grade/objective once. Count both optimizer starts separately."""
    audits = list(audits)
    result = _group(audits)
    starts = [s for a in audits for s in a["starts"]]
    result["starts"] = dict(_group(starts), count=len(starts), feasible=sum(s["feasible"] for s in starts))
    for key in ("reset", "fitted"):
        scores = [r[key]["predictability"] for a in audits for r in a["controls"].values()
                  if r["scope"] in SCOPES and not r[key]["inactive"]]
        result[key + "_predictability"] = float(np.mean(scores))
    result["predictability"] = .5 * (result["reset_predictability"] + result["fitted_predictability"])
    return result
