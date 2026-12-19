"""Unweighted modCAM16 UCS errors grouped by target J′, C′ and hue."""
import numpy as np


def regions(target):
    lightness = target[:, 0]
    chroma = np.linalg.norm(target[:, 1:], axis=1)
    hue = np.degrees(np.arctan2(target[:, 2], target[:, 1])) % 360
    j_bin = np.searchsorted([25., 50., 75.], lightness, side="right")
    c_bin = np.searchsorted([5., 25.], chroma, side="right")
    masks = {}
    j_labels = ("J<25", "25<=J<50", "50<=J<75", "J>=75")
    for j, label in enumerate(j_labels):
        masks[label] = j_bin == j
        masks[f"{label}, C<5"] = (j_bin == j) & (c_bin == 0)
    masks.update({"C<5": c_bin == 0, "5<=C<25": c_bin == 1, "C>=25": c_bin == 2})
    for start in range(0, 360, 60):
        sector = (hue >= start) & (hue < start + 60) & (c_bin > 0)
        label = f"{start}<=h<{start+60}"
        masks[label] = sector
        for j, j_label in enumerate(j_labels):
            for c, level in ((1, "5<=C<25"), (2, "C>=25")):
                masks[f"{label}, {j_label}, {level}"] = sector & (j_bin == j) & (c_bin == c)
    return masks


def summarize(target, candidate):
    if not len(target):
        return {"count": 0, "mean_delta_e": None, "p95_delta_e": None,
                "mean_signed_lightness": None, "mean_signed_chroma": None}
    residual = candidate - target
    delta = np.linalg.norm(residual, axis=1)
    chroma = np.linalg.norm(candidate[:, 1:], axis=1) - np.linalg.norm(target[:, 1:], axis=1)
    return {"count": len(target), "mean_delta_e": float(delta.mean()),
            "p95_delta_e": float(np.percentile(delta, 95)),
            "mean_signed_lightness": float(residual[:, 0].mean()),
            "mean_signed_chroma": float(chroma.mean())}


def summarize_regions(target, candidate, masks):
    return {name: summarize(target[mask], candidate[mask]) for name, mask in masks.items()}
