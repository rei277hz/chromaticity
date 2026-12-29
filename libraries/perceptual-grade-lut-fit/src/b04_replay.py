"""Replay the frozen B04 finalists, matched references and hue-guard comparisons."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from numpy.polynomial import Legendre, Polynomial

from . import alt_order_run as run, b02_replay, b03_model, b03_replay, b04_model, full
from .b03_replay import controls, sensitivity
from .b04_model import BUDGET


HALF = (0,)
_sensitivity_scores = partial(b03_replay._sensitivity_scores, half_ids=HALF)


def curves(design, theta):
    data = b03_replay.curves(design, theta)
    rotations = np.asarray(theta[full.WARP])[2:-1:5]
    data["min_hue_gap"] = float(np.min(np.mod(60. + np.roll(rotations, -1) - rotations, 360.)))
    return data


def _stencil():
    """Project each sampled half onto degree six, then differentiate at its first point."""
    # The orthogonal basis keeps endpoint curvature accurate on narrow spans.
    samples = np.linspace(-1., 1., b03_replay._STEPS + 1)
    matrix = np.polynomial.legendre.legvander(samples, 6)
    basis = [Legendre.basis(i) for i in range(7)]
    weights = [[2.**d * p.deriv(d)(-1.) for p in basis] for d in (1, 2)]
    return np.asarray(weights) @ np.linalg.pinv(matrix)


_WEIGHTS = _stencil()


def _derivatives(segment, width):
    slope, curvature = _WEIGHTS @ (segment - segment[:, :1]).T
    return slope / width, curvature / width**2


def _ramp(design):
    """Independent reference polynomial for each rising half, including the C6 reference."""
    if design.color in (5, 6):
        return Polynomial([0., 0., 1.])
    geometry = getattr(design, "geometry", 0)
    if geometry == 8:
        return Polynomial([0., 0., 0., 0., 5., -6., 2.])
    if geometry == 9:
        return Polynomial([0., 0., 0., 10. / 3., -5., 4., -4. / 3.])
    return Polynomial([0., 0., 0., 2., -1.])


def _peaks(ramp, knots, bands):
    """Find peak absolute geometric curvature and |d²q/dv²| on all three displayed guides."""
    first, second = ramp.deriv(), ramp.deriv(2)
    curvature = acceleration = 0.
    for i in (0, 2):
        # Both halves share the peak derivative. The narrower half has
        # proportionately larger curvature for every reflected t.
        extent = knots[i + 2] - knots[i]
        width = np.min(np.diff(knots[i:i + 3]))
        for rate in np.abs(bands[:, i // 2 + 1] - bands[:, i // 2]) / extent:
            if rate == 0.:
                continue
            # Extrema of |q''| / (1 + q'²)^(3/2). On these ramps q''
            # keeps one sign and attains its largest magnitude at t=1/2.
            speed2 = 1. + first**2 * rate**2
            roots = (second.deriv() * speed2 - 3. * rate**2 * first * second**2).roots()
            t = np.r_[0., .5, 1., roots.real[(np.abs(roots.imag) < 1.e-8) & (roots.real > 0.) & (roots.real < 1.)]]
            peak = np.abs(second(t)) * rate / width
            curvature = max(curvature, float(np.max(peak / (1. + (first(t) * rate)**2)**1.5)))
            acceleration = max(acceleration, float(peak.max()))
    return dict(max_curvature=curvature, max_second_derivative=acceleration)


def profile_check(design, data):
    if isinstance(design, b03_model.Design):
        ramp = _ramp(design)
        result = b03_replay.profile_check(design, data, ramp=ramp, derivatives=_derivatives)
        if result["passed"]:
            guides = data["guides"]
            knots = np.asarray(design.saturation)
            bands = np.asarray(guides["x"])[:, np.searchsorted(guides["v"], knots[::2])]
            result.update(_peaks(ramp, knots, bands))
    else:
        result = b03_replay.profile_check(design, data)
    result["min_hue_gap"] = data["min_hue_gap"]
    return result


def replay(args):
    return b02_replay.replay(args, entry=b04_model.entry, budget=BUDGET, scores=_sensitivity_scores,
                             series=curves, diagnostics=sensitivity, profile=profile_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    lanes = len(b04_model.REFERENCES) + 6
    if args.index < lanes:
        run.pin(args.index, lanes)
    else:
        run.pin(args.index - lanes, 2)
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
