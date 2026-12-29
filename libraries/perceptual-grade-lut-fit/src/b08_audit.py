"""B08 control travel, including the joint cost of both regional edits and their crossover."""
from functools import partial
from statistics import fmean, median

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b02_color, b02_replay, b03_feasibility, b03_replay
from . import b06_audit as prior, b07_audit as shadow
from . import b08_model as model


def _names(design):
    names = design.names()
    return tuple(names[i] for i in design.regional_indices)


@partial(jax.jit, static_argnums=0, static_argnames=("model",))
def _sweeps(design, units, masks, *, model=model):
    """Sweep one control at a time on the three displayed guides before compression."""
    knots = alt_order_knots.knots(design.locations)
    h = b02_color.height(jnp.linspace(0., 1., 257), knots[0][-1])
    indices = jnp.array(design.regional_indices)

    def one(z, active):
        theta = model.decode(z, active, design)

        def sweep(i):
            def measure(value):
                changed = model.decode(z.at[i].set(value), active, design)
                _, prepared = model.prepare(changed, knots, design)
                return design.guides(changed, knots, h, prepared).ravel()

            return jax.vmap(measure)(jnp.asarray(shadow._STEPS))

        return theta, model.midpoint(design, theta), jax.vmap(sweep)(indices)

    return jax.vmap(one)(units, masks)


def _records(design, units, modes, *, screening=False, model=model, edit=model.edit):
    names = _names(design)
    masks = np.array([design.mask(m) for m in modes])
    thetas, shifts, sweeps = jax.device_get(_sweeps(design, units, masks, model=model))
    # B08 changes the regional coordinates only. Reuse the isolated B07 Tone sweeps.
    tones = np.asarray(shadow._sweep(design, units, masks, model=model))
    for z, mode, theta, delta, sweep, tone in zip(units, modes, thetas, shifts, sweeps, tones, strict=True):
        records = prior._controls(design, mode, z, theta, edit=edit)
        curves = dict(zip((*shadow._names(design), *names), (*tone, *sweep), strict=True))
        for name, row in records.items():
            shadow._flag(row, curves.get(name))
        for name, amount in zip(names[:2], delta, strict=True):
            row = records[name]
            row["midpoint"] = float(amount)
            # Count the same physical displacement even on a nonlinear saturation law.
            if abs(amount) >= .225 * (1. - 2. * prior._EXACT):
                row["old_limit"] = row["problematic"] = True
        if design.crossover:
            row = records[names[2]]
            row["scope"] = "appearance"
            if np.max(np.abs(delta)) <= 1.e-12:
                row.update(status="inactive", problematic=False)
        if screening:
            # Before chart replay, approximate local independence by differencing
            # neighboring guide samples around each fitted control.
            j = np.minimum((z[list(design.regional_indices)] * (len(shadow._STEPS) - 1)).astype(int),
                           len(shadow._STEPS) - 2)
            x = np.arange(len(j))
            changes = sweep[x, j + 1] - sweep[x, j]
            pairs, _ = prior._pairs(changes, np.zeros(len(j)))
            for name, p in zip(names, pairs, strict=True):
                records[name]["fitted"] = dict(overlap=dict(amount=float(p.max())))
        yield records


def _regional(design, audits, total):
    """Sum active control hits, counting simultaneous limits separately within a fit."""
    stats = {}
    for name in _names(design):
        cells = [audit["controls"][name] for audit in audits]
        active = [r for r in cells if r["status"] != "inactive"]
        groups = [[s["controls"][name] for s in a.get("starts", [])
                   if s["controls"][name]["status"] != "inactive"] for a in audits]
        starts = [r for group in groups for r in group]
        stats[name] = dict(
            **{k: sum(r[k] for r in active)
               for k in ("exact", "near", "nominal_near", "effective_near", "old_limit", "problematic")},
            active=len(active), starts_exact=sum(r["exact"] for r in starts),
            starts_near=sum(r["near"] for r in starts), repeats=sum(shadow._repeated(g) for g in groups),
            strength=median(r["strength"] for r in active) if active else None,
            overlap=fmean(r["fitted"]["overlap"]["amount"] for r in active) if active else None)
    crossover = stats.get("tonal_crossover", {})
    totals = {k: sum(row[k] for row in stats.values())
              for k in ("exact", "near", "nominal_near", "effective_near", "old_limit", "problematic",
                        "starts_exact", "starts_near", "repeats")}
    return dict(**totals, per_control=stats, other_flags=total["pressure"] - totals["problematic"],
                crossover_overlap=crossover.get("overlap"), crossover_strength=crossover.get("strength"),
                crossover_active=crossover.get("active", 0))


def screen(design, rows, units):
    modes = [r[0] for r in rows] + ["xyz"]
    units = np.vstack([*units, design.origin])
    *fits, reset = _records(design, units, modes, screening=True)
    result = shadow._screen(design, units, modes, fits, reset)
    result["regional"] = _regional(design, [dict(controls=r) for r in fits], result)
    return result


def _intent(design, i, theta):
    if i not in design.regional_indices:
        return shadow._intent(design, i, theta)
    low, _, mid, _, high = np.asarray(model.effective_levels(design, theta))
    v = prior._V
    if i == design.regional_indices[0]:
        return "regional", v < mid, 1.
    if i == design.regional_indices[1]:
        return "regional", v > mid, 1.
    # A higher crossover extends the shadows and withdraws the highlights.
    left, right = design.regional_indices[:2]
    return "regional", (v > low) & (v < high), np.sign(np.where(v < mid, theta[left], -theta[right]))


def audit(design, backend, mode, fit, scene, target, keep, weights, train):
    return shadow.audit(design, backend, mode, fit, scene, target, keep, weights, train,
                        model=model, records=_records, intent=_intent, pairs=design.regional_indices,
                        allowed_starts=(2, 4))


def scores(design, backend, mode, fit, scene, target, keep, weights, train, *, audit=audit):
    args = design, backend, mode, fit, scene, target, keep, weights, train
    half = (0, 2) if len(fit["starts"]) == 4 else (0,)
    result = b03_replay._sensitivity_scores(*args, half_ids=half)
    if len(fit["starts"]) == 4:
        # Leaving out one of four is no longer a single-start check. Score
        # any missing singletons after training has frozen the winner.
        starts, score = b02_replay._scorer(*args)
        known = {r["start"]: r for r in (*result["omit"], result["half"])}
        selected = [b03_feasibility.choose(fit, (i,)) for i in sorted(starts)]
        result["single"] = [known[i] if i in known else score(i) for i in selected]
    fit["audit"] = audit(*args)
    return result


def summary(audits, design):
    audits = list(audits)
    result = shadow.summary(audits, design)
    result["regional"] = _regional(design, audits, result)
    return result
