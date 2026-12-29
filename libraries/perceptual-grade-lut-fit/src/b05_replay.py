"""Replay B05 finalists and locate each regional transition's sharpest point."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_color, b02_model, b02_replay
from . import b03_replay, b04_replay, b05_model, stages
from .b03_replay import sensitivity


_GUIDES = (.25, .5, .75)


def curves(design, theta):
    data = b04_replay.curves(design, theta)
    if design.color == 7:
        # An independently evaluated, global-only response at the same three
        # input saturations is the reference for the entire neutral interval.
        knots = alt_order_knots.knots(design.locations)
        q = jnp.array(_GUIDES)
        points = jnp.stack((jnp.ones_like(q), stages._decode_saturation(q), jnp.zeros_like(q)), axis=1)
        moved = b02_model.advance("S", theta, points, knots, design)
        data["global_guides"] = b02_color.saturation(moved).tolist()
    return data


def _extrema(first, second, rate):
    """Extrema on a rising half, before scaling by its inverse width."""
    # x' = rate G'(t), |x''| = rate G''(t) / width. The reflected
    # half has the same magnitudes with its local coordinate reversed.
    # On the second half of [0,1], G'' decreases while G' increases.
    # Geometric curvature can therefore peak only at or below t = 1/2.
    speed2 = 1. + (rate * first)**2
    roots = (second.deriv() * speed2 - 3. * rate**2 * first * second**2).roots()
    t = np.r_[.5, roots.real[(np.abs(roots.imag) < 1.e-8) & (roots.real > 0.) & (roots.real < .5)]]
    curvature = rate * second(t) / (1. + (rate * first(t))**2)**1.5
    i = int(curvature.argmax())
    return float(curvature[i]), float(t[i]), float(rate * second(.5))


def _peaks(design, bands):
    """Report both peaks for all four active halves, excluding constant spans."""
    ramp = b04_replay._ramp(design)
    first, second = ramp.deriv(), ramp.deriv(2)
    levels = design.saturation
    halves = []
    for j, (a, b, c) in enumerate((levels[:3], levels[-3:])):
        rates = np.abs(bands[:, j + 1] - bands[:, j]) / (c - a)
        peaks = [_extrema(first, second, rate) for rate in rates]
        i = max(range(len(peaks)), key=lambda k: peaks[k][0])
        k = max(range(len(peaks)), key=lambda k: peaks[k][2])
        for endpoint in (a, c):
            width = abs(b - endpoint)
            halves.append(dict(
                max_curvature=peaks[i][0] / width,
                curvature_v=endpoint + (b - endpoint) * peaks[i][1],
                curvature_guide=_GUIDES[i],
                max_second_derivative=peaks[k][2] / width,
                second_derivative_v=.5 * (endpoint + b),
                second_derivative_guide=_GUIDES[k]))
    return dict(halves=halves, max_curvature=max(h["max_curvature"] for h in halves),
                max_second_derivative=max(h["max_second_derivative"] for h in halves))


def peaks(design, guides):
    """Use the fitted guide amplitudes, including B04 three-control references."""
    heights = np.asarray(design.saturation)[[0, 2, -1]]
    v, x = np.asarray(guides["v"]), np.asarray(guides["x"])
    indices = np.searchsorted(v, heights)
    if (x.shape != (3, len(v)) or indices[-1] >= len(v)
            or not np.array_equal(v[indices], heights) or not np.isfinite(x).all()):
        raise ValueError("Expected complete guides on the fitted landmarks")
    return _peaks(design, x[:, indices])


def standardized(design):
    """Reset global controls and use full regional travel with a neutral middle.

    Each transition is independent. Changing either sign reflects its guide
    horizontally about the neutral response and leaves both peaks unchanged.
    """
    q = np.asarray(_GUIDES)[:, None]
    return _peaks(design, q + q * (1. - q) * np.array([.9, 0., .9]))


def profile_check(design, data):
    result = b03_replay.profile_check(design, data, ramp=b04_replay._ramp(design),
                                      derivatives=b04_replay._derivatives)
    result.update(min_hue_gap=data["min_hue_gap"], max_neutral_error=None)
    result.setdefault("inflection_span", None)
    if not result["passed"]:
        return result
    guides = data["guides"]
    result.update(peaks(design, guides))
    if design.color == 7 and (isinstance(design, b05_model.Design) or "global_guides" in data):
        v, x = np.asarray(guides["v"]), np.asarray(guides["x"])
        band = (v >= design.saturation[2]) & (v <= design.saturation[-3])
        reference = np.asarray(data.get("global_guides"))
        if reference.shape != (3,) or not np.isfinite(reference).all():
            result["passed"] = False
        else:
            result["max_neutral_error"] = float(np.abs(x[:, band] - reference[:, None]).max())
            result["passed"] &= result["max_neutral_error"] <= 1.e-10
    return result


def replay(args):
    row = b02_replay.replay(args, entry=b05_model.entry, budget=b05_model.BUDGET,
                            scores=b04_replay._sensitivity_scores, series=curves,
                            diagnostics=sensitivity, profile=profile_check)
    row["standardized"] = standardized(b05_model.Design.read(row["design"]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.index, b05_model.LANES)
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
