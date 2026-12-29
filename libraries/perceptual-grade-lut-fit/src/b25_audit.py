"""Audit frozen B25 physical edits, curve geometry and signed open chart replay."""
from functools import partial

import jax
import numpy as np

from . import alt_order_knots, b02_color, b09_layout, b15_model, b15_report
from . import b25_layout as layout, b25_model as model, f9_model, linear


_EPS = 1.e-6
_HUE = f9_model._ANCHORS[:, 2]
_PROTECTION = f9_model._PROTECTION


def _travel(d, z, theta):
    """Compute remaining travel while holding all other displayed sliders fixed."""
    # Optimizer units differ from DCTL slider units for white, spread,
    # headings, conditional input EVs, and logarithmic Neutral Protection.
    frac = z.copy()
    frac[:9] = (theta[:9] - linear.LOWER) / (linear.UPPER - linear.LOWER)
    lo, hi = d.ev_limits
    frac[9:12] = (np.log2(theta[9:12] / d.reset[9:12]) - lo) / (hi - lo)
    frac[_PROTECTION] = (theta[_PROTECTION] - .008) / (1.5 - .008)
    nominal = np.column_stack((frac, 1. - frac))
    room = nominal.copy()
    room[9:12] = d.travel(theta)

    # Intersect the two lines at the fitted white with the CAT16 polygon.
    margins = linear._PLANES @ np.r_[theta[1:3], 1.]
    for axis in range(2):
        column = linear._PLANES[:, axis]
        width = linear.UPPER[1 + axis] - linear.LOWER[1 + axis]
        for side, derivative in enumerate((column, -column)):
            use = derivative > 0.
            room[1 + axis, side] = np.min(margins[use] / derivative[use]) / width

    # A heading can wrap, but crossing the other direction or its opposite
    # makes the Linear matrix singular. Both spreads have strictly positive
    # radii throughout the fit, so only this angular separation matters.
    vectors = linear._ANCHORS - linear.WHITE_XY
    angles = np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0])) + theta[7:9]
    gap = (angles[0] - angles[1]) % 180.
    room[7] = np.array([gap, 180. - gap]) / 360.
    room[8] = room[7, ::-1]
    # At ±180° the Warp slider crosses a seam. Only contact with a
    # neighboring destination stops a continuous edit on the circle.
    turns = theta[_HUE]
    gaps = (60. + np.roll(turns, -1) - turns) % 360.
    margin = (gaps - d.hue_gap) / 360.
    room[_HUE] = np.column_stack((np.roll(margin, 1), margin))
    return nominal, np.maximum(room, 0.)


def _controls(d, mode, z, theta, physical, *, travel=_travel):
    nominal, room = travel(d, z, theta)
    names = dict(zip(np.flatnonzero(d.mask("xyz")), physical["grade"], strict=True))
    if mode == "aces":
        names.update(zip(model.OUTPUT, physical["output"], strict=True))
    result = {}
    for i, name in names.items():
        output = i in model.OUTPUT
        cyclic = i in (7, 8) or i in _HUE
        if ((i in model.OUTPUT[1:] and theta[model.STRENGTH] == 0.)
                or (i == _PROTECTION and not np.any(theta[f9_model._ANCHORS[:, 0]]))):
            status = "inactive"
        elif not cyclic and nominal[i].min() <= _EPS:
            status = "default" if abs(theta[i] - d.reset[i]) <= _EPS else "endpoint"
        elif room[i].min() <= _EPS:
            status = "blocked"
        elif room[i].min() <= .05 + 1.e-12:
            status = "near"
        else:
            status = "interior"
        scope = "output" if output else "grade"
        result[name] = dict(scope=scope, value=physical[scope][name], status=status,
                            room=room[i].tolist(), cyclic=bool(cyclic))
    return result


def _prepare(theta, target, d):
    return b15_model.prepare(theta, target, d.variant)


def _regional(d, thetas, *, prepare=_prepare):
    """Check the actual regional guides in normalized plot coordinates."""
    levels = np.asarray(d.saturation)
    widths = np.diff(levels)
    peak = d.regional_peak
    curvatures = b09_layout.peaks(d)
    v = levels[:-1, None] + widths[:, None] * np.linspace(0., 1., 257)
    h = b02_color.height(v.ravel(), peak)
    knots = alt_order_knots.knots(d.locations)

    def guides(theta):
        curve = prepare(theta, knots[0], d)
        color = b02_color.prepare(theta, curve, d.family, d.color, levels=levels)
        color = color._replace(target=color.target.at[-1].set(peak))
        return d.guides(theta, knots, h, color)

    # Include both full-strength signs independently of the fitted settings.
    ends = np.tile(d.reset, (2, 1))
    ends[:, list(d.regional_indices)] = np.array([-1., 1.])[:, None] * np.asarray(d.authority)
    samples = np.vstack([d.reset, thetas, ends])
    x = np.asarray(jax.jit(jax.vmap(guides))(samples)).reshape(len(samples), 3, *v.shape)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite B25 regional guide")
    a, b = x[..., :1], x[..., -1:]
    overshoot = np.maximum(np.minimum(a, b) - x, x - np.maximum(a, b))
    direction = np.sign(b - a) * np.array([1., -1., 1., -1.])[:, None]
    wrong = -np.diff(x, n=2, axis=-1) * direction
    _, blend, *_ = b02_color._axis(peak)
    return dict(widths=widths.tolist(), curvatures=curvatures.tolist(), peak_curvature=float(curvatures.max()),
                unblended=bool(blend == 1.), max_overshoot=float(overshoot.max(initial=0.)),
                max_wrong_bend=float(wrong.max(initial=0.)),
                reset_error=float(np.max(np.abs(x[0] - np.array([.25, .5, .75])[:, None, None]))))


@partial(jax.jit, static_argnums=(0, 3))
def _replay(d, theta, scene, engine=model):
    opened = engine.grade(theta, scene, design=d)
    inverse = engine.grade(theta, opened, design=d, inverse=True)
    return opened, inverse


def _roundtrip(d, theta, scene, *, engine=model):
    opened, recovered = _replay(d, theta, scene, engine)
    if not np.isfinite(opened).all() or not np.isfinite(recovered).all():
        raise ValueError("Nonfinite B25 open replay")
    # Match the T17 signed chart criterion. One common denominator per
    # pixel avoids amplifying near-zero channels of strongly colored inputs.
    scale = np.abs(scene).max(axis=1)
    error = np.abs(np.asarray(recovered) - scene).max(axis=1)
    ratio = error / np.maximum(3.e-5, 1.e-4 * scale)
    return dict(max_error=float(error.max()), max_ratio=float(ratio.max()),
                failures=int((ratio > 1.).sum())), np.asarray(opened)


def audit(d, records, scene, *, engine=model, regional_shape=True, domain_factory=layout.Domain,
          prepare=_prepare, travel=_travel, responses=b15_report._responses):
    """Replay the open Grade for every winning control vector, bypassing Output."""
    scene = np.asarray(scene)
    if not records or scene.ndim != 2 or scene.shape[1] != 3 or not len(scene) or not np.isfinite(scene).all():
        raise ValueError("Expected fitted B25 grades and a finite AP1 chart")
    failures, grades, thetas = [], [], []
    reset_theta = np.asarray(engine.decode(d.origin, d.mask("aces"), d))
    reset_replay, identity = _roundtrip(d, reset_theta, scene, engine=engine)
    err = np.max(np.abs(identity - scene).max(axis=1) / (1. + np.abs(scene).max(axis=1)))
    reset = dict(identity_error=float(err), roundtrip=reset_replay,
                 control_error=float(np.max(np.abs(reset_theta - d.reset))))
    if err > 1.e-8 or reset_replay["failures"] or reset["control_error"] > 1.e-10:
        failures.append("neutral reset")
    if regional_shape:
        domain = domain_factory(d)
        if not domain.valid(domain.base):
            failures.append("landmark bounds")
    counts = {f"{scope}_{key}": 0 for scope in ("grade", "output") for key in ("endpoints", "blocked", "near")}
    target = alt_order_knots.knots(d.locations)[0]
    for record in records:
        label, mode = record["grade"], record["mode"]
        z = np.asarray(record["unit"], dtype=float)
        if mode not in ("xyz", "aces") or z.shape != d.origin.shape or not np.all((z >= 0.) & (z <= 1.)):
            raise ValueError("Invalid B25 fitted controls")
        if not d.certified(d.warp_values(z)):
            failures.append(f"{label} Warp certificate")
        theta = np.asarray(engine.decode(z, d.mask(mode), d))
        thetas.append(theta)
        physical = engine.controls(d, theta, mode)
        controls = _controls(d, mode, z, theta, physical, travel=travel)
        for name, control in controls.items():
            status = control["status"]
            if status in ("endpoint", "blocked", "near"):
                key = "endpoints" if status == "endpoint" else status
                counts[control["scope"] + "_" + key] += 1
                if control["scope"] == "grade" and status != "near":
                    failures.append(f"{label} {name} {status}")
        # Positive secants and knot tangents imply monotonicity of every
        # rational quadratic interval and the terminal linear extension.
        _, _, secants, slopes = prepare(theta, target, d)
        if not np.all(np.r_[secants, slopes] > 0.):
            failures.append(f"{label} nonmonotonic Tone")
        replay, _ = _roundtrip(d, theta, scene, engine=engine)
        if replay["failures"]:
            failures.append(f"{label} open round trip")
        grades.append(dict(grade=label, mode=mode, grade_controls=physical["grade"], output=physical["output"],
                           travel=controls, roundtrip=replay, minimum_knot_slope=float(np.min(slopes))))

    regional = _regional(d, thetas, prepare=prepare) if regional_shape else None
    if regional is not None:
        if not regional["unblended"] or regional["reset_error"] > 1.e-10:
            failures.append("regional axis or reset")
        if regional["peak_curvature"] > 15. + 1.e-12:
            failures.append("regional curvature")
        if max(regional["max_overshoot"], regional["max_wrong_bend"]) > 1.e-10:
            failures.append("regional overshoot or inflection")
    initial, *fitted = responses(d, grades)
    for row, response in zip(grades, fitted, strict=True):
        row["tone"] = response
    tone = dict(reset=initial, **{key: b15_report._distribution(row[key] for row in fitted)
                                 for key in ("peak_curvature", "residual_share", "low_residual_share")
                                 if key in initial})
    return dict(failures=failures, grades=grades, reset=reset, regional=regional, tone=tone, **counts,
                roundtrip_failures=sum(row["roundtrip"]["failures"] for row in grades),
                roundtrip_max_ratio=max(row["roundtrip"]["max_ratio"] for row in grades))
