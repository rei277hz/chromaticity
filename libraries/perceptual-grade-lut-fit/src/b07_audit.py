"""B07. Measure remaining effective travel and separate independent shadow edits."""
from functools import partial
from statistics import fmean, median

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b04_replay, b06_audit as prior, b07_model as model, b07_tone, tone


_STEPS = np.linspace(0., 1., 65)
_NITS = tone.INPUT_WHITE_NITS * np.exp2(np.linspace(-16., 0., 257))


def _names(design):
    names = design.names()
    return tuple(names[i] for i in design.shadow_indices)


@partial(jax.jit, static_argnums=0, static_argnames=("model",))
def _sweep(design, units, masks, *, model=model, nits=_NITS):
    """Use fixed neutral input rays. Output is H–K brightness after Tone, before Black Level."""
    target = alt_order_knots.knots(design.locations)[0]
    rays = 100. * tone._neutral_j(jnp.asarray(nits))
    indices = jnp.array(design.shadow_indices, dtype=int)

    def one(z, active):
        def evaluate(unit):
            theta = model.decode(unit, active, design)
            prepared = b07_tone.prepare(theta, target, design)
            return b07_tone.remap(rays, prepared)

        def sweep(i):
            return jax.vmap(lambda value: evaluate(z.at[i].set(value)))(jnp.asarray(_STEPS))

        return jax.vmap(sweep)(indices)
    return jax.vmap(one)(units, masks)


def _travel(unit, curves):
    """Integrate RMS distances along the response path, interpolating the fitted position."""
    if not np.isfinite(curves).all():
        raise ValueError("Nonfinite B07 sweep")
    lengths = np.sqrt(np.mean(np.diff(curves, axis=0)**2, axis=-1))
    span = float(lengths.sum())
    strength = float(np.sqrt(np.mean((curves[-1] - curves[0])**2)))
    if span <= 1.e-12:
        return dict(strength=strength, effective_travel=[0., 0.], effective_near=True, path=span)
    lower = float(np.clip(np.interp(unit, _STEPS, np.r_[0., np.cumsum(lengths)]) / span, 0., 1.))
    return dict(strength=strength, effective_travel=[lower, 1. - lower],
                effective_near=min(lower, 1. - lower) <= prior._STEP + 1.e-12, path=span)


def _flag(row, sweep=None):
    """Count independently blocked travel without charging inactive or neutral endpoints."""
    if row["constrained"] and row["status"] not in ("inactive", "neutral"):
        row["problematic"] = True
    if sweep is not None:
        row["nominal_near"] = row["near"]
        row.update(_travel(row["unit"], sweep))
        row["near"] |= row["effective_near"]
        if row["near"] and row["status"] == "interior":
            row["status"] = "near"


def _records(design, units, modes):
    names = _names(design)
    masks = np.array([design.mask(m) for m in modes])
    thetas = np.asarray(_decode(design, units, masks))
    sweeps = np.asarray(_sweep(design, units, masks)) if names else [()] * len(units)
    for z, mode, theta, sweep in zip(units, modes, thetas, sweeps, strict=True):
        records = prior._controls(design, mode, z, theta)
        for name, row in records.items():
            _flag(row, sweep[names.index(name)] if name in names else None)
        yield records


@partial(jax.jit, static_argnums=0)
def _decode(design, units, masks):
    return jax.vmap(lambda z, active: model.decode(z, active, design))(units, masks)


@partial(jax.jit, static_argnums=0)
def _response(design, units, masks):
    """Shortlist with unweighted local Tone edits on the same rays as the range test."""
    target = alt_order_knots.knots(design.locations)[0]
    rays = 100. * tone._neutral_j(jnp.asarray(_NITS))

    def one(z, active):
        theta = model.decode(z, active, design)
        return b07_tone.remap(rays, b07_tone.prepare(theta, target, design))

    return jax.vmap(jax.vmap(one, in_axes=(0, None)))(units, masks)


def _screen_pairs(design, units, modes):
    indices = (9, *design.shadow_indices)
    changes = []
    for z in units:
        travel = prior._travel(design, z)
        moved = [z]
        for i in indices:
            down, up = travel[i]
            step = min(prior._LOCAL, up) if up >= down else -min(prior._LOCAL, down)
            moved.append(prior._move(design, z, i, step))
        changes.append(moved)
    values = np.asarray(_response(design, np.array(changes), np.array([design.mask(m) for m in modes])))
    return [prior._pairs(y[1:] - y[0], np.zeros(len(indices)))[0] for y in values]


def _repeated(starts):
    """Count a fit once when two or more starts reached the same end."""
    low = sum(r["exact"] and r["unit"] < .5 for r in starts)
    return max(low, sum(r["exact"] for r in starts) - low) >= 2


def _shadow(design, audits, total):
    names = _names(design)
    inputs = design.names()[9]
    other = total["pressure"]
    stats = {}
    for name in names:
        rows = [a["controls"][name] for a in audits]
        groups = [[s["controls"][name] for s in a.get("starts", [])] for a in audits]
        starts = [s for group in groups for s in group]
        repeated = sum(_repeated(group) for group in groups)
        other -= sum(r["problematic"] for r in rows)
        stats[name] = dict(
            exact=sum(r["exact"] for r in rows), near=sum(r["near"] for r in rows),
            nominal_near=sum(r["nominal_near"] for r in rows),
            effective_near=sum(r["effective_near"] for r in rows),
            starts_exact=sum(r["exact"] for r in starts), starts_near=sum(r["near"] for r in starts),
            repeats=repeated, strength=median(r["strength"] for r in rows),
            strength_reset=median(r["reset"]["strength"] for r in rows),
            overlap=fmean(r["fitted"]["pairs"][inputs]["overlap"] for r in rows))
    both = (fmean(a["controls"][names[0]]["fitted"]["pairs"][names[1]]["overlap"] for a in audits)
            if len(names) == 2 else 0.)
    totals = {k: sum(s[k] for s in stats.values())
              for k in ("exact", "near", "nominal_near", "effective_near", "starts_exact", "starts_near", "repeats")}
    return dict(**totals, other_flags=other, per_control=stats, mutual=both,
                overlap=max((r["overlap"] for r in stats.values()), default=0.),
                strength=min((r["strength"] for r in stats.values()), default=0.),
                strength_reset=min((r["strength_reset"] for r in stats.values()), default=0.))


def screen(design, rows, units):
    """Approximate independence with isolated controls. Finalists use full-chart Grade responses."""
    modes = [r[0] for r in rows] + ["xyz"]
    units = np.vstack([*units, design.origin])
    *fits, reset = _records(design, units, modes)
    return _screen(design, units, modes, fits, reset)


def _screen(design, units, modes, fits, reset):
    names = _names(design)
    if names:
        for records, overlap in zip(fits, _screen_pairs(design, units[:-1], modes[:-1]), strict=True):
            for i, name in enumerate(names, 1):
                pairs = {key: dict(overlap=float(overlap[i, j]))
                         for j, key in enumerate((design.names()[9], *names)) if j != i}
                records[name].update(fitted=dict(pairs=pairs), reset=dict(strength=reset[name]["strength"]))
    audits = [dict(controls=r) for r in fits]
    result = prior._group(audits)
    result["shadow"] = _shadow(design, audits, result)
    return result


@partial(jax.jit, static_argnums=(0, 2))
def _shadow_intent(design, theta, second):
    """Match the fixed input rays used by the isolated finite differences."""
    target = alt_order_knots.knots(design.locations)[0]
    prepared = b07_tone.prepare(theta, target, design)
    source = prepared[0]
    edges = jnp.r_[source, 1.25 * source[-1]]
    t = (jnp.arange(32) + .5) / 32.
    h = (edges[:-1, None] + jnp.diff(edges)[:, None] * t).ravel()
    return b07_tone.intent(prepared, h, second=second)


def _intent(design, i, theta):
    if i in design.shadow_indices:
        mask, sign = _shadow_intent(design, theta, bool(i == len(theta) - 1))
        return "tone", np.asarray(mask), np.asarray(sign)
    return prior._intent(design, i, theta)


def audit(design, backend, mode, fit, scene, target, keep, weights, train, *, model=model, records=_records,
          intent=_intent, pairs=(), allowed_starts=(2,), edit=model.edit):
    """Review frozen settings and independently optimized starts, including rejected starts."""
    starts = sorted(fit["starts"], key=lambda s: s["start"])
    if len(starts) not in allowed_starts or [s["start"] for s in starts] != list(range(len(starts))):
        raise ValueError("Invalid matched audit starts")
    unit = np.asarray(fit["unit"])
    units = np.vstack([unit, design.origin, *(s["best_unit"] for s in starts)])
    if not np.all((units >= 0.) & (units <= 1.)):
        raise ValueError("B07 fit outside the control domain")
    controls, reset, *others = records(design, units, [mode] * len(units))
    alternates = [dict(start=s["start"], feasible=s["feasibility"]["passed"], controls=c)
                  for s, c in zip(starts, others, strict=True)]
    base = prior._cost(design, backend, mode, controls, unit, scene, target, keep, weights, train, model=model, edit=edit)
    if not np.isclose(base["train"], fit["loss"], atol=1.e-9, rtol=1.e-6):
        raise ValueError("B07 audit does not reproduce the frozen training score")
    retained = np.flatnonzero(keep)
    rows = retained[np.linspace(0, len(retained) - 1, min(prior._ROWS, len(retained)), dtype=int)]
    for key, z, state in (("reset", design.origin, reset), ("fitted", unit, controls)):
        stats = prior._sensitivity(design, mode, z, scene[rows], model=model, intent=intent, edit=edit,
                                   pairs=(*design.shadow_indices, *pairs))
        for name, data in stats.items():
            if "strength" in state[name]:
                data["strength"] = state[name]["strength"]
                data["inactive"] = state[name]["status"] == "inactive"
            controls[name][key] = data
    return dict(controls=controls, starts=alternates, chart_rows=len(rows), base=base)


def scores(design, backend, mode, fit, scene, target, keep, weights, train):
    args = design, backend, mode, fit, scene, target, keep, weights, train
    result = b04_replay._sensitivity_scores(*args)
    fit["audit"] = audit(*args)
    return result


def summary(audits, design):
    """Apply the two-slider budget to the pair jointly. Each slider must stand on its own."""
    audits = list(audits)
    result = prior.summary(audits)
    result["shadow"] = _shadow(design, audits, result)
    return result
