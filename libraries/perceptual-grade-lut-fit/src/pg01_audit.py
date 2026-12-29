"""Check production Output over every Density tick with an independent capacity reader."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax
import numpy as np

from . import b16_cone, b27_audit, b27_capacity, pg01_model as model, pg01_spec as spec


def _product(a, b, c):
    """Coefficients of three linear factors in (1-t) and t, in order of increasing t power."""
    low, middle, high = a[0]*b[0], a[0]*b[1] + a[1]*b[0], a[1]*b[1]
    return np.stack((low*c[0], low*c[1] + middle*c[0], middle*c[1] + high*c[0], high*c[1]))


def _density_bounds(gamut):
    """Bound d log B / d log |J| on both sides of every moving atlas edge."""
    table = b27_capacity.tables()[b27_capacity.GAMUTS.index(gamut)].astype(float)
    hue = b16_cone._angles(table[:, :3], 1)
    hue = np.column_stack((hue, hue[:, 0] + 360.))
    radius_inverse = np.column_stack((table[:, 3:], table[:, 3]))

    def rows(x):
        return np.stack((x[:-1], x[1:]))

    u = rows(b16_cone._response_grid(1)[:, None])
    width = rows(np.diff(hue, axis=1))
    difference = rows(np.diff(radius_inverse, axis=1))
    bounds = []
    # At any fixed row position t, elasticity is a ratio of linear functions
    # of the hue fraction, so its extremes are at the two angular edges.
    for edge in (slice(None, -1), slice(1, None)):
        a = rows(radius_inverse[:, edge])
        # Differentiate at fixed hue, accounting for the edge's motion with t.
        slope = (a[1] - a[0])*width - np.diff(hue[:, edge], axis=0)*difference
        # Both cubics use the same nonnegative basis. A positive denominator
        # makes their ratio a weighted mean of the coefficient ratios.
        denominator = _product(a, width, (u[1] - u[0],)*2)
        if not np.all(denominator > 0.):
            raise ValueError(f"{gamut} has a degenerate capacity cell")
        bounds.append((1. - _product(u, 1. - u, slope) / denominator) / spec.GAMMA)
    # d log C' / d log x = 1 + ln(2) D E 4x/(1+x)^2, with x the compressed
    # fraction. The last factor peaks at one where x is one.
    extrema = (float(np.min(bounds)), float(np.max(bounds)))
    minimum = min(1. + np.log(2.)*d*e for d in (spec.DENSITY_MIN, spec.DENSITY_MAX) for e in extrema)
    if not minimum > 0.:
        raise ValueError(f"{gamut} Density may reverse absolute chroma at fixed hue")
    return dict(cells=width[0].size, elasticity=extrema, min_log_slope=float(minimum))


def audit():
    compiled = jax.jit(model.compress, static_argnames=("gamut",))

    def compress(*args, gamut):
        return np.asarray(compiled(*args, gamut=gamut))

    densities = (spec.DENSITY_MIN, -.4, -.2, 0., .2, .4, spec.DENSITY_MAX)
    report = b27_audit.audit({model.OUTPUT_LAW: compress}, densities)
    report["calibration_sha256"] = model.calibration_sha256()
    for gamut, laws in report["gamuts"].items():
        row = laws[model.OUTPUT_LAW]
        row["absolute_chroma_bounds"] = _density_bounds(gamut)
        signed = row["signed"]
        errors = ("sign_errors", "direction_errors", "reset_errors")
        if any(signed[k] for k in errors) or signed["max_hue_vector_error"] > 1.e-12:
            raise ValueError(f"{gamut} signed Output failed: {signed}")
        full = [row["full_strength_primaries"]]
        for sweep in row["strength_sweeps"]:
            if sweep["chroma_reversals"] or sweep["relative_chroma_reversals"] or sweep["lightness_reversals"]:
                raise ValueError(f"{gamut} Strength direction failed: {sweep}")
            full.append(sweep["gamut"]["1.0"])
        for check in full:
            if check["outside_capacity_fraction"] or check["negative_rgb_fraction"]:
                raise ValueError(f"{gamut} full Strength probe failed: {check}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(exist_ok=True, parents=True)
    (output / "audit.json").write_text(json.dumps(audit(), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
