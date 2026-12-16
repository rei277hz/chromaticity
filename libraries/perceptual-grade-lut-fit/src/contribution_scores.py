"""Independent scoring against the tetrahedral interpolant of the encoded Kodak cube."""
import numpy as np
from colour.algebra import table_interpolation_tetrahedral

from . import cube, linear, metric, oracle


SAMPLE_SEED = 2383001
RAMP_COUNT = 128


def off_grid(size):
    cells = np.indices((size - 1,) * 3).reshape(3, -1).T[:, ::-1]
    rng = np.random.default_rng(SAMPLE_SEED)
    offset = rng.integers(1, 2**24, size=cells.shape) / 2**24
    interiors = (cells + offset) / (size - 1)
    ramp = np.repeat(((np.arange(RAMP_COUNT) + .5) / RAMP_COUNT)[:, None], 3, axis=1)
    return interiors, ramp


def target_at(rows, points):
    size = round(len(rows)**(1/3))
    # .cube stores r fastest; Colour's table addresses [r, g, b, channel].
    rgb_table = rows.reshape(size, size, size, 3).transpose(2, 1, 0, 3)
    codes = table_interpolation_tetrahedral(points, rgb_table)
    return metric.reference_ucs(codes**2.4)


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


def scorer(path):
    _, rows = cube.load_cube(path)
    interiors, ramp = off_grid(round(len(rows)**(1/3)))
    samples = np.vstack((interiors, ramp))
    scene = linear.cineon_to_ap1(samples)
    target, gray = np.split(target_at(rows, samples), [len(interiors)])
    masks = regions(target)
    lightness = np.searchsorted([25., 50., 75.], gray[:, 0], side="right")

    def score(settings, *, variant="full"):
        _, result = oracle.replay(settings, scene, variant=variant)
        output, gray_output = np.split(result, [len(interiors)])
        return {"uniform": summarize(target, output), "gray_ramp": summarize(gray, gray_output),
                "gray_by_lightness": [summarize(gray[lightness == i], gray_output[lightness == i])
                                      for i in range(4)],
                "regions": {name: summarize(target[mask], output[mask]) for name, mask in masks.items()}}
    return score
