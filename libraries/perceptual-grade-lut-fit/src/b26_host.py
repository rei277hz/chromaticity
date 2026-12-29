"""Replay post-Output AP1 through the pinned OpenDRT v1.1.0 CPU host."""
import subprocess

import numpy as np

from . import b22_fit, linear, optimizer, xyz


def display_linear(host, rgb):
    """Keep signed ACEScg inputs and undo only the Standard preset's Rec.1886 encoding."""
    data = np.ascontiguousarray(rgb, dtype="<f4")
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError("Expected finite AP1 triples for OpenDRT")
    output = subprocess.run([host], input=data.tobytes(), stdout=subprocess.PIPE, check=True)
    codes = np.frombuffer(output.stdout, dtype="<f4").reshape(data.shape)
    if not np.all((codes >= 0.) & (codes <= 1.)):
        raise ValueError("Invalid OpenDRT SDR code values")
    return codes.astype(np.float64) ** 2.4


def verify(host, rgb, target, source, mass, scores):
    """Independently measure both weightings and enforce a 0.1% relative error limit."""
    if source.size not in (256, 512) or np.shape(rgb) != target.shape or target.shape != source.pixels.shape:
        raise ValueError("Expected a complete paired OpenDRT chart")
    uniform = b22_fit.weights(source, target, "aces", mass, "uniform")
    keep = uniform > 0.
    if np.any(mass[~keep] != 0.) or not np.all(np.isfinite(mass) & (mass >= 0.)):
        raise ValueError("Invalid OpenDRT photographic weights")
    predicted = display_linear(host, rgb) @ linear.REC709_TO_XYZ_D65.T
    residual = xyz.reference_ucs(predicted[keep]) - xyz.reference_ucs(target[keep])
    splits = {"validation": keep} if source.size == 512 else dict(zip(("fit", "holdout"), source.halves()))
    result = {}
    for split, mask in splits.items():
        for prefix, weights in (("", mass), ("uniform_", uniform)):
            name = prefix + split
            actual = optimizer.replay_loss(residual[mask[keep]], weights[mask & keep])
            expected = scores[name]
            if not (0. <= expected < np.inf and abs(actual - expected) <= .001 * expected):
                raise ValueError(f"OpenDRT {name} MSE disagrees with host ({expected} vs {actual})")
            result[name] = dict(mse=actual, relative_error=abs(actual - expected) / expected if expected else 0.)
    return result
