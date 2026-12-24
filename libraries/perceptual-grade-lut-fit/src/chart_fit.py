"""Shared chart inputs and diagnostics for the fit studies."""
import numpy as np

from . import linear, optimizer, xyz

MODES = ("xyz", "aces")


def target_coordinates(pixels, mode):
    """The EXR is already in the comparison domain, scene or display linear XYZ."""
    if mode not in MODES:
        raise ValueError(f"Unknown EXR scoring mode {mode}")
    return xyz.reference_ucs(pixels)


def training_inputs(chart, target, weights, mode):
    # Restrict all worker inputs before either transform. Zero-mass rows have
    # no effect on the objective and still participate in the final diagnostics.
    supported = ~chart.holdout & (weights > 0.)
    scene = chart.pixels[supported] @ linear.XYZ_D65_TO_AP1.T
    return scene, target_coordinates(target[supported], mode), weights[supported]


def _statistics(residual, mask, size, weights=None):
    rows = np.flatnonzero(mask)
    stats = optimizer.statistics(residual[rows], None if weights is None else weights[rows])
    row, column = divmod(int(rows[stats.pop("worst_vertex")]), size)
    stats["worst_pixel"] = {"x": column, "y": row}
    return stats


def coverage(chart, weights):
    result = {}
    for name, mask in zip(("fit", "holdout"), chart.halves(), strict=True):
        mass = weights[mask]
        result[name] = {
            "pixels": len(mass),
            "supported_pixels": int(np.count_nonzero(mass)),
            "effective_samples": float(mass.sum()**2 / np.dot(mass, mass)),
            "regional_mass": {
                region: float(weights[mask & (chart.region == i)].sum())
                for i, region in enumerate(chart.regions)
            },
        }
    return result
