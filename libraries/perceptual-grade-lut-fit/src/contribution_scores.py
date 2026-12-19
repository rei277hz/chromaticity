"""Independent scoring against the tetrahedral interpolant of the encoded Kodak cube."""
import numpy as np
from colour.algebra import table_interpolation_tetrahedral

from . import cube, linear, metric, oracle
from .color_regions import regions, summarize, summarize_regions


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
                "regions": summarize_regions(target, output, masks)}
    return score
