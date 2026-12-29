"""Photographic coverage and independent slider response at the global Saturation stage."""

from functools import partial
from itertools import combinations

import jax
import numpy as np

from . import b25_saturation_model as model, linear, stages


BINS = (0., .05, .15, .30, .50, .70, 1.)
PROBE_WIDTH = .01
MIN_TRAVEL = .05
NEGLIGIBLE_LOCAL = 1.e-4
NEGLIGIBLE_SPAN = .01
EPS = 1.e-14
_SCALE = float(stages.chroma_slope.SATURATION_AXIS_SCALE)
_TRACE = jax.jit(model.before_saturation, static_argnames=("design",))


def saturation(points):
    """Normalized chroma-to-lightness ratio, including signed lightness and black."""
    c = np.hypot(points[..., 1], points[..., 2])
    radius = np.hypot(c, _SCALE * points[..., 0])
    return np.divide(c, radius, out=np.zeros_like(c), where=radius > 0.)


def coverage(q, weights, pivot, *, anchors=()):
    if (q.ndim != 1 or weights.shape != q.shape or not len(q)
            or not np.all(np.isfinite(q) & (q >= 0.) & (q <= 1.))
            or not np.all(np.isfinite(weights) & (weights > 0.))
            or not np.isclose(weights.sum(), 1., rtol=0., atol=1.e-12)):
        raise ValueError("Expected supported saturation positions and normalized photo weights")
    result = dict(bins=list(BINS), photo_mass=np.histogram(q, BINS, weights=weights)[0].tolist(),
                  supported_pixels=len(q), effective_samples=float(1. / (weights @ weights)),
                  pivot=None if pivot is None else float(pivot),
                  below_pivot=None if pivot is None else float(weights[q < pivot].sum()))
    if anchors:
        result.update(anchors=list(anchors),
                      photo_mass_below_anchors=[float(weights[q < anchor].sum()) for anchor in anchors])
    return result


def _rms(values, weights):
    return float(np.sqrt(weights @ values**2))


def _local_change(q, lo, hi):
    return (q[1] - q[0]) * PROBE_WIDTH / (hi - lo)


def response(fitted, probes, positions, weights):
    """Measure displacements with the incoming colors fixed.

    The probe order is local low, local high, full low, full high.
    Use endpoint distances for travel and a separate local finite difference
    for the response near the frozen fit. Neither enters the fit objective.
    """
    u, lo, hi = positions
    q = saturation(probes)
    local = _local_change(q, lo, hi)
    chart = (probes[1] - probes[0]) * PROBE_WIDTH / (hi - lo)
    point = saturation(fitted)
    sides = np.array([_rms(q[i] - point, weights) for i in (2, 3)])
    travel = sides / sides.sum() if sides.sum() > EPS else np.zeros(2)
    physical = [u, 1. - u]
    rms = _rms(local, weights)
    peak = float(np.max(np.abs(local)))
    span = _rms(q[3] - q[2], weights)
    status = "inactive" if peak <= EPS else "negligible" if rms < NEGLIGIBLE_LOCAL else "active"
    result = dict(physical_travel=physical, effective_travel=travel.tolist(), endpoint_rms=sides.tolist(),
                  travel_passed=bool(min(*physical, *travel) >= MIN_TRAVEL - 1.e-12),
                  rms_per_percent=rms, peak_per_percent=peak,
                  chart_rms_per_percent=float(np.sqrt(weights @ np.sum(chart**2, axis=-1))),
                  span_rms=span, negligible_span=span < NEGLIGIBLE_SPAN, status=status,
                  probe_low=lo, probe_high=hi)
    return result, local


@partial(jax.jit, static_argnames=("design", "mode"))
def _apply_choices(design, mode, points, theta, probes):
    active = design.mask(mode)

    def evaluate(z):
        values = model.decode(z, active, design)
        return model.apply_saturation(values, points, design=design)

    fitted = model.apply_saturation(theta, points, design=design)
    return fitted, jax.vmap(evaluate)(probes)


@partial(jax.jit, static_argnames=("design",))
def _apply(design, theta, points):
    return model.apply_saturation(theta, points, design=design)


def curve(design, theta, pivot, *, unit=None, mode="xyz"):
    """Sample the fitted law and optional slider responses on positive J_A rays."""
    markers = model.LGG_ANCHORS if pivot is None else (pivot,)
    q = np.unique(np.r_[np.linspace(0., 1., 257), markers])
    j = np.where(q < 1., 100., 0.)
    root = np.sqrt((1. - q) * (1. + q))
    c = _SCALE * 100. * np.divide(q, root, out=np.ones_like(q), where=root > 0.)
    src = np.column_stack((j, c, np.zeros_like(c)))
    slider_response = None
    if unit is None:
        dst = np.asarray(_apply(design, theta, src))
    else:
        specs, probes = _slider_probes(design, unit, mode)
        dst, values = map(np.asarray, _apply_choices(design, mode, src, theta, probes))
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite saturation curve probes")
        sampled = values.reshape((len(specs), 4, *dst.shape))
        slider_response = {name: _local_change(saturation(probes[:2]), lo, hi).tolist()
                           for (name, (_, lo, hi)), probes in zip(specs, sampled, strict=True)}
    if not np.isfinite(dst).all():
        raise ValueError("Nonfinite saturation curve")
    actual = saturation(dst)
    secants = np.diff(actual) / np.diff(q)
    result = dict(input=q.tolist(), output=actual.tolist(), min_slope=float(secants.min()),
                  max_slope=float(secants.max()), endpoint_error=float(max(abs(actual[0]), abs(1. - actual[-1]))),
                  ja_gain=[None if height == 0. else float(value / height) for height, value in zip(j, dst[:, 0])])
    if slider_response is not None:
        result["slider_response"] = slider_response
    return result


def _slider_probes(design, unit, mode):
    names = design.names()
    active = design.mask(mode)
    probes, specs = [], []
    indices = model.LGG_CONTROLS if getattr(design, "saturation_variant", None) == model.LGG else (
        model.CONTRAST, model.GAIN, model.PIVOT)
    for i in indices:
        if not active[i]:
            continue
        u = float(unit[i])
        lo, hi = max(u - .5 * PROBE_WIDTH, 0.), min(u + .5 * PROBE_WIDTH, 1.)
        specs.append((names[i], (u, lo, hi)))
        for value in (lo, hi, 0., 1.):
            edited = unit.copy()
            edited[i] = value
            probes.append(edited)
    return specs, np.asarray(probes)


def measure(design, theta, unit, mode, source, mass):
    """Report a frozen grade's 256 holdout or complete 512 chart."""
    unit, mass = np.asarray(unit, dtype=float), np.asarray(mass, dtype=float)
    if (unit.shape != design.origin.shape or not np.all((unit >= 0.) & (unit <= 1.))
            or mass.shape != (len(source.pixels),) or not np.all(np.isfinite(mass) & (mass >= 0.))):
        raise ValueError("Invalid saturation diagnostic controls or photo weights")
    if source.size == 256:
        split, support = "holdout", source.holdout & (mass > 0.)
    elif source.size == 512:
        split, support = "validation", mass > 0.
    else:
        raise ValueError("Expected the 256-chart holdout or 512-chart independent replay")
    weights = mass[support]
    if not len(weights):
        raise ValueError("No photographic mass in saturation diagnostic split")
    weights = weights / weights.sum()
    scene = source.pixels[support] @ linear.XYZ_D65_TO_AP1.T
    points = _TRACE(theta, scene, design=design)
    pivot = model.pivot_value(theta, design)
    specs, probes = _slider_probes(design, unit, mode)
    fitted, values = map(np.asarray, _apply_choices(design, mode, points, theta, probes))
    if not (np.isfinite(points).all() and np.isfinite(fitted).all() and np.isfinite(values).all()):
        raise ValueError("Nonfinite chart values in saturation response")
    responses, vectors, cosines = {}, {}, []
    for (name, positions), samples in zip(specs, values.reshape((len(specs), 4, *fitted.shape)), strict=True):
        responses[name], local = response(fitted, samples, positions, weights)
        if responses[name]["status"] != "inactive":
            vectors[name] = local * np.sqrt(weights)
    for (a, u), (b, v) in combinations(vectors.items(), 2):
        cosine = np.clip((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1., 1.)
        cosines.append(dict(first=a, second=b, cosine=float(cosine)))
    anchors = model.LGG_ANCHORS if pivot is None else ()
    result = coverage(saturation(np.asarray(points)), weights, pivot, anchors=anchors)
    profile = curve(design, theta, pivot, unit=unit if anchors else None, mode=mode)
    return dict(result, split=split, curve=profile, response=responses, response_cosines=cosines)
