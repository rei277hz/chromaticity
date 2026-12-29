"""Replay frozen B03 fits on the training, holdout and independent charts."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_color, b02_model, b02_replay as prior
from . import b03_feasibility, b03_model, control_appearance, control_scores, stages, tone
from .b02_replay import controls


BUDGET = b03_model.BUDGET
HALF = (0, 2)  # One local and one wide Sobol draw.
_STEPS = 16


def _tone_axis(design):
    target = alt_order_knots.knots(design.locations)[0]
    return np.asarray(b02_color.position(target, target[-1])).clip(0., 1.)


def _grid(design, levels=None):
    # Include the exact landmarks and flat tails, plus all Tone anchors.
    knots = np.asarray(design.saturation if levels is None else levels)
    body = np.linspace(knots[:-1], knots[1:], _STEPS, axis=1, endpoint=False).ravel()
    return np.unique(np.r_[0., knots[0] / 2., body, knots[-1], (knots[-1] + 1.) / 2., 1., _tone_axis(design)])


@partial(jax.jit, static_argnums=0)
def _pixels(design, theta, h):
    """Isolate Color and Saturation on signed rays of the three displayed saturations."""
    # Saturation at zero is the limit along each ray. Use a nonzero probe.
    raw = stages._decode_saturation(jnp.array([.25, .5, .75]))
    rays = jnp.stack((jnp.array([1., -1., 1.]), -.6 * raw, .8 * raw), axis=1)
    scale = tone.ray_gain(1., tone.HK * raw[:, None], jnp.maximum(h, 1.e-8), False)
    points = rays[:, None, :] * scale[..., None]
    knots = alt_order_knots.knots(design.locations)
    moved = b02_model.advance("F", theta, points, knots, design)
    return b02_color.saturation(b02_model.advance("S", theta, moved, knots, design))


def curves(design, theta):
    if not isinstance(design, b03_model.Design):
        return prior.curves(design, theta)
    # A fitted crossover moves both bend points with the middle landmark.
    # Change just the sampling grid. The pixel path applies the edit itself.
    levels = design.effective_levels(theta) if hasattr(design, "effective_levels") else None
    v = _grid(design, levels)
    h = b02_color.height(v, design.locations[7])
    data = prior.curves(design, theta, h)
    if levels is not None:
        data["effective_levels"] = np.asarray(levels).tolist()
    guides = data["guides"]
    # Use the requested coordinates for the finite-difference stencils, after
    # checking the algebraic height conversion against the actual plot axis.
    guides["axis_error"] = float(np.max(np.abs(np.asarray(guides["v"]) - v)))
    guides["v"] = v.tolist()
    pixels = np.asarray(_pixels(design, jnp.asarray(theta), h))
    guides["pixel_error"] = float(np.max(np.abs(pixels - guides["x"])))
    return data


def _derivatives(segment, width):
    """One-sided derivatives at the first of five equally spaced positions, exact through degree four."""
    samples = segment[:, ::_STEPS // 4]
    first = samples @ np.array([-25., 48., -36., 16., -3.]) / (3. * width)
    second = samples @ np.array([35., -104., 114., -56., 11.]) * (4. / 3.) / width**2
    return first, second


def _inflections(knots, tone_axis, bands):
    # q' is affine in the signed color adjustment, with positive multiplier.
    # Every guide therefore changes curvature at exactly the same positions.
    delta = np.diff(bands, axis=1)
    signs = np.sign(np.where(np.abs(delta) <= 1.e-12, 0., delta)).sum(axis=0)
    curvature = np.r_[signs[0], -signs[0], signs[1], -signs[1]]
    changes = curvature[1:] * curvature[:-1] < 0.
    # B05 can separate the two transitions by a constant interval. A
    # change across that interval cannot be placed at a single height.
    span = None
    if knots[2] < knots[-3] and changes[1]:
        span = [float(knots[2]), float(knots[-3])]
        changes[1] = False
    flips = knots[[1, 2, -2]][changes]
    counts = [int(np.sum((flips > left + 1.e-12) & (flips < right - 1.e-12)))
              for left, right in zip(tone_axis[:-1], tone_axis[1:], strict=True)]
    result = dict(tone_inflections=counts, inflection_v=flips.tolist())
    if len(knots) == 6:
        result["inflection_span"] = span
    return result


def profile_check(design, data, *, ramp=None, derivatives=_derivatives):
    """Check the expected polynomial and actual join derivatives on the displayed guides."""
    if not isinstance(design, b03_model.Design):
        return prior._profile(design, data)
    smooth = design.color in (7, 8)
    result = dict(passed=False, smooth=smooth, max_curvature_jump=None, tone_inflections=[0] * 4,
                  inflection_v=[])
    guides = data["guides"]
    v, x = np.asarray(guides["v"]), np.asarray(guides["x"])
    if (not np.array_equal(v, _grid(design)) or x.shape != (3, len(v)) or not np.isfinite(x).all()
            or np.any(np.diff(x, axis=0) <= 0.) or x.min() < 0. or x.max() > 1.):
        return result
    knots = np.asarray(design.saturation)
    bands = x[:, np.searchsorted(v, knots[[0, 2, -1]])]
    result.update(_inflections(knots, _tone_axis(design), bands))
    # A rising half goes from 0 to 1 with slope 2 at the bend.
    # Reflecting the second half changes its curvature sign.
    if ramp is None:
        def ramp(t):
            return t**3 * (2. - t) if smooth else t**2
    residual = slope_jump = curvature_jump = reversal = overshoot = wrong_bow = 0.
    prior_slope = prior_curvature = np.zeros(3)
    # Each three-point transition has a forward and a reflected half.
    # Never differentiate across a neutral band, which may have zero width.
    for i, start in enumerate((0, 1, len(knots) - 3, len(knots) - 2)):
        if i == 2 and len(knots) == 6:
            neutral = (v >= knots[2]) & (v <= knots[-3])
            residual = max(residual, float(np.abs(x[:, neutral] - bands[:, 1:2]).max()))
            slope_jump = max(slope_jump, float(np.abs(prior_slope).max()))
            curvature_jump = max(curvature_jump, float(np.abs(prior_curvature).max()))
            prior_slope = prior_curvature = np.zeros(3)
        left, right = knots[start:start + 2]
        width = right - left
        span = (v >= left) & (v <= right)
        t = ((right - v[span]) if i % 2 else (v[span] - left)) / width
        j = i // 2
        first = start - i % 2
        extent = knots[first + 2] - knots[first]
        delta = (bands[:, j + 1] - bands[:, j])[:, None]
        fraction = width / extent * ramp(t)
        expected = bands[:, j:j + 1] + delta * (1. - fraction if i % 2 else fraction)
        residual = max(residual, float(np.abs(x[:, span] - expected).max()))
        indices = np.searchsorted(v, np.linspace(left, right, _STEPS + 1))
        segment = x[:, indices]
        direction = np.sign(delta)
        reversal = max(reversal, float((-direction * np.diff(segment)).max()))
        bow = -direction if i % 2 else direction
        wrong_bow = max(wrong_bow, float((-bow * np.diff(segment, n=2)).max()))
        overshoot = max(overshoot, float((np.ptp(segment, axis=1) - np.abs(segment[:, -1] - segment[:, 0])).max()))
        slope, curvature = derivatives(segment, width)
        slope_jump = max(slope_jump, float(np.abs(slope - prior_slope).max()))
        curvature_jump = max(curvature_jump, float(np.abs(curvature - prior_curvature).max()))
        reverse, prior_curvature = derivatives(segment[:, ::-1], width)
        prior_slope = -reverse
    slope_jump = max(slope_jump, float(np.abs(prior_slope).max()))
    curvature_jump = max(curvature_jump, float(np.abs(prior_curvature).max()))
    for where, col in ((v <= knots[0], 0), (v >= knots[-1], 2)):
        residual = max(residual, float(np.abs(x[:, where] - bands[:, col:col + 1]).max()))
    result.update(max_residual=residual, max_slope_jump=slope_jump, max_curvature_jump=curvature_jump,
                  max_overshoot=overshoot, max_reversal=reversal, max_wrong_bow=wrong_bow,
                  axis_error=guides["axis_error"], pixel_error=guides["pixel_error"])
    result["passed"] = (max(residual, overshoot, reversal, wrong_bow) <= 1.e-10 and slope_jump <= 1.e-8
                        and (not smooth or curvature_jump <= 1.e-6) and guides["axis_error"] <= 1.e-10
                        and guides["pixel_error"] <= 1.e-10)
    return result


def _intent(name, direction, *, v, knots):
    """Expected support includes the flat extensions controlled by the outer sliders."""
    if name == "shadow_color":
        return v < knots[2], 1.
    if name == "highlight_color":
        return v > knots[-3], 1.
    if name == "midtone_color":
        return (v > knots[0]) & (v < knots[-1]), 1.
    all_spans = np.ones_like(v, dtype=bool)
    if name == "color_balance":
        return all_spans, np.where(v < knots[2], -1., 1.)
    return all_spans, np.sign(direction)


def sensitivity(design, theta, *, reset=False):
    """Measure edits on each fitted support, weighting by actual plot height including both tails."""
    knots = np.asarray(design.saturation) if isinstance(design, b03_model.Design) else _tone_axis(design)
    edges = np.unique(np.r_[0., knots, 1.])
    widths = np.diff(edges)
    v = (edges[:-1, None] + widths[:, None] * (np.arange(_STEPS) + .5) / _STEPS).ravel()
    heights = b02_color.height(v, design.locations[7])
    weight = np.tile(np.repeat(np.sqrt(widths * len(widths)), _STEPS), 3)
    intent = partial(_intent, v=np.tile(v, 3), knots=knots)
    saturation = design.mask("xyz")[control_appearance.PIVOT]

    def measure(name, jac, i, finite, steps, exempt):
        matrix = jac * weight
        # The last two probes are Saturation and Saturation Contrast.
        # A removed control cannot explain away another slider's movement.
        if not saturation:
            matrix = np.delete(matrix, -2, axis=0)
        row = prior._measure_control(name, matrix, i, finite * weight, steps, exempt, intent=intent)
        row["contrast_overlap"] = control_scores.projected_share(matrix[i], matrix[-1:].T)
        row["global_overlap"] = row["contrast_overlap"]
        row["saturation_overlap"] = None
        if saturation:
            row["saturation_overlap"] = control_scores.projected_share(matrix[i], matrix[-2:-1].T)
            row["global_overlap"] = control_scores.projected_share(matrix[i], matrix[-2:].T)
        return row

    return prior.sensitivity(design, theta, reset=reset, guide_heights=heights, measure_color=measure)


def _sensitivity_scores(design, backend, mode, fit, scene, target, keep, weights, train, *, half_ids=HALF):
    """Re-select feasible starts using frozen training checks before scoring the winning alternates."""
    starts, score = prior._scorer(design, backend, mode, fit, scene, target, keep, weights, train)
    choose = partial(b03_feasibility.choose, fit)
    ids = sorted(starts)
    best = choose(ids)
    half = choose(half_ids)
    omissions = [choose(j for j in ids if j != i) for i in ids]
    if (fit["start"] != best or not np.isclose(fit["loss"], score(best)["loss"], rtol=1.e-6, atol=1.e-9)
            or not np.allclose(fit["unit"], design.origin if best is None
                               else starts[best]["best_unit"], atol=1.e-12, rtol=0.)):
        raise ValueError("Unexpected B03 winning start")
    return dict(half=score(half), omit=[score(index) for index in omissions])


def replay(args):
    return prior.replay(args, entry=b03_model.entry, budget=BUDGET, scores=_sensitivity_scores,
                        series=curves, diagnostics=sensitivity, profile=profile_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.index, b03_model.LANES)
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
