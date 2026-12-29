"""Audit fitted B26 open grades on signed AP1 charts and photographic support."""
from functools import partial

import jax
import numpy as np

from . import alt_order_knots, b15_report, b25_audit, b25_model
from . import b25_saturation_diagnostics as probes, b26_model as model


def _supports(size, weights):
    """Align the sparse response samples without excluding any pixels from round trips."""
    if weights is None:
        return {"uniform": (np.arange(size), np.full(size, 1. / size))}
    if len(weights) != 2:
        raise ValueError("Expected aligned 256 holdout and 512 photo weights")
    start, result = 0, {}
    for split, w in zip(("holdout", "validation"), weights, strict=True):
        w = np.asarray(w, dtype=float)
        if (w.ndim != 1 or not np.all(np.isfinite(w) & (w >= 0.)) or not 0. < w.sum() < np.inf):
            raise ValueError("Invalid B26 photographic support")
        ids = np.flatnonzero(w)
        result[split] = start + ids, w[ids] / w.sum()
        start += len(w)
    if start != size:
        raise ValueError("Chart lengths disagree with B26 response weights")
    return result


@partial(jax.jit, static_argnums=(0,))
def _before(d, theta, scene):
    return model.grade(theta, scene, design=d, before=True)


@partial(jax.jit, static_argnums=(0,))
def _global(d, points, units):
    knots = alt_order_knots.knots(d.locations)

    def apply(z):
        theta = model.decode(z, d.mask("xyz"), d)
        return model.saturation(theta, points, knots, d)

    return jax.vmap(apply)(units)


def _responses(d, unit, points, support):
    # The global controls have linear physical coordinates. Measure the effect
    # of each with the actual incoming colors fixed, including for Threshold
    # whose response vanishes when Softness is zero.
    names = d.names()
    added = ~b25_model.design().mask("xyz")
    positions, units = [], [unit]
    for i in d.global_indices:
        u = float(unit[i])
        lo, hi = max(0., u - probes.PROBE_WIDTH / 2.), min(1., u + probes.PROBE_WIDTH / 2.)
        positions.append((names[i], (u, lo, hi), bool(added[i])))
        for v in (lo, hi, 0., 1.):
            edit = unit.copy()
            edit[i] = v
            units.append(edit)
    values = np.asarray(_global(d, points, np.asarray(units)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite B26 saturation response")
    result = {}
    for split, (ids, weights) in support.items():
        response = {}
        for j, (name, spec, new) in enumerate(positions):
            samples = values[1 + 4 * j:5 + 4 * j][:, ids]
            measurement, _ = probes.response(values[0, ids], samples, spec, weights)
            response[name] = dict(measurement, new=new)
        result[split] = response
    return result


def _response_failures(label, responses):
    for split, controls in responses.items():
        for name, response in controls.items():
            if not response["new"]:
                continue
            if response["status"] != "active" or response["negligible_span"]:
                yield f"{label} {name} has negligible response on {split}"
            elif not response["travel_passed"]:
                yield f"{label} {name} lacks 5% travel on {split}"


@partial(jax.jit, static_argnums=(0,))
def _geometry(d, theta):
    curve = model.prepare(theta, alt_order_knots.knots(d.locations)[0], d)
    return curve, b15_report._bend(curve)


def _tone(d, theta):
    (source, target, secants, tangents), bend = _geometry(d, theta)
    if not all(np.isfinite(x).all() for x in (source, target, secants, tangents, bend)):
        raise ValueError("Nonfinite B26 Tone geometry")
    # Positive secants and tangents imply strictly increasing rational
    # quadratic intervals. The terminal extension uses the last secant.
    monotone = all(np.all(np.diff(x) > 0.) for x in (source, target)) and np.all(np.r_[secants, tangents] > 0.)
    return dict(monotone=bool(monotone), source_j=source.tolist(), target_j=target.tolist(),
                secants=secants.tolist(), tangents=tangents.tolist(), peak_curvature=float(bend[0]),
                peak_source_j=float(bend[1]), minimum_slope=float(bend[2]), maximum_slope=float(bend[3]))


def audit(d, records, scene, *, weights=None):
    """Replay both charts in full. Supply weights with training entries zeroed on 256."""
    scene = np.asarray(scene, dtype=float)
    if not records or scene.ndim != 2 or scene.shape[1] != 3 or not len(scene) or not np.isfinite(scene).all():
        raise ValueError("Expected fitted B26 grades and finite signed AP1 pixels")
    support = _supports(len(scene), weights)
    failures, grades, thetas = [], [], []
    active = d.mask("xyz")
    reset_theta = np.asarray(model.decode(d.origin, active, d))
    replay, identity = b25_audit._roundtrip(d, reset_theta, scene, engine=model)
    err = np.max(np.abs(identity - scene).max(axis=1) / (1. + np.abs(scene).max(axis=1)))
    reset = dict(identity_error=float(err), roundtrip=replay,
                 control_error=float(np.max(np.abs(reset_theta - d.reset))))
    initial = _tone(d, reset_theta)
    if (err > 1.e-8 or replay["failures"] or reset["control_error"] > 1.e-10
            or not initial["monotone"] or not d.certified(d.warp_values(d.origin))):
        failures.append("neutral reset")
    counts = dict(grade_endpoints=0, grade_blocked=0, grade_near=0)
    for record in records:
        label = record["grade"]
        z = np.asarray(record["unit"], dtype=float)
        if record["mode"] != "xyz" or z.shape != d.origin.shape or not np.all((z >= 0.) & (z <= 1.)):
            raise ValueError("Expected open XYZ settings in the B26 unit box")
        if not d.certified(d.warp_values(z)):
            failures.append(f"{label} Warp certificate")
        theta = np.asarray(model.decode(z, active, d))
        thetas.append(theta)
        physical = model.controls(d, theta, "xyz")
        travel = b25_audit._controls(d, "xyz", z, theta, physical)
        for name, control in travel.items():
            status = control["status"]
            if status in ("endpoint", "blocked", "near"):
                counts["grade_endpoints" if status == "endpoint" else "grade_" + status] += 1
                if status != "near":
                    failures.append(f"{label} {name} {status}")
        tone = _tone(d, theta)
        if not tone["monotone"]:
            failures.append(f"{label} nonmonotonic Tone")
        replay, _ = b25_audit._roundtrip(d, theta, scene, engine=model)
        if replay["failures"]:
            failures.append(f"{label} open round trip")
        responses = _responses(d, z, _before(d, theta, scene), support)
        failures.extend(_response_failures(label, responses))
        grades.append(dict(grade=label, mode="xyz", grade_controls=physical["grade"], output=None,
                           travel=travel, roundtrip=replay, minimum_knot_slope=min(tone["tangents"]),
                           tone=tone, response=responses))

    # Regional C7 uses its own levels and peak, independent of Tone tangents.
    # These are the isolated regional guides before the final global taper.
    regional = b25_audit._regional(d, thetas)
    if not regional["unblended"] or regional["reset_error"] > 1.e-10:
        failures.append("regional axis or reset")
    if regional["peak_curvature"] > 15. + 1.e-12:
        failures.append("regional curvature")
    if max(regional["max_overshoot"], regional["max_wrong_bend"]) > 1.e-10:
        failures.append("regional overshoot or inflection")
    return dict(failures=failures, grades=grades, reset=reset, regional=regional, **counts,
                tone=dict(reset=initial, peak_curvature=b15_report._distribution(
                    row["tone"]["peak_curvature"] for row in grades)),
                roundtrip_failures=sum(row["roundtrip"]["failures"] for row in grades),
                roundtrip_max_ratio=max(row["roundtrip"]["max_ratio"] for row in grades))
