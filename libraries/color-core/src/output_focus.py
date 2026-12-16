"""Hue-dependent Focus J for the two-dimensional C–J Output chart."""

import numpy as np

from .modcam16 import GAMMA, OPPONENT
from .output_capacity import _CAT, _WHITE


HUE_STEPS = 1440
ANCHORS = tuple(range(30, 360, 60))


def cusp_table(fl, aw, to_rgb):
    """Sample the six RGB edges at unit white, preserving all six corner hues.

    The nearest uniform knot moves to each corner. A single index correction
    then suffices to locate any interval in the shader and in JAX.
    """
    corners = np.array(((1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
                        (0., 1., 1.), (0., 0., 1.), (1., 0., 1.)))
    samples = 16384
    t = np.arange(samples)[:, None] / samples
    rgb = corners[:, None, :] + t * (np.roll(corners, -1, axis=0) - corners)[:, None, :]
    xyz = rgb.reshape(-1, 3) @ np.linalg.inv(to_rgb).T
    cones = (xyz @ _CAT.T) / (_CAT @ _WHITE)
    p = (fl * np.abs(cones)) ** .42
    response = np.sign(cones) * 400. * p / (27.13 + p)
    ja = 100. * ((response @ np.array([2., 1., .05])) / aw) ** GAMMA
    a, b = (response @ OPPONENT.T).T
    hue = np.degrees(np.arctan2(b, a)) % 360.
    knots = np.linspace(0., 360., HUE_STEPS + 1)
    vertices = hue[::samples]
    knots[np.rint(vertices * HUE_STEPS / 360.).astype(int)] = vertices
    if knots[0] != 0. or knots[-1] != 360. or np.any(np.diff(knots) <= 0.):
        raise ValueError("Invalid unit-cube hue intervals")
    heights = np.interp(knots, hue, ja, period=360.)
    if not np.all((heights > 1.) & (heights < 99.)):
        raise ValueError("Unit-cube cusp outside Focus J adjustment margins")
    return knots, heights


def direct_focus_j(hue, handles):
    """Interpolate six absolute lightnesses, wrapping smoothly through zero degrees."""
    position = (np.asarray(hue) % 360. - ANCHORS[0]) / 60.
    index = np.floor(position).astype(int)
    t = position - index
    controls = np.asarray(handles)
    left = controls[index % 6]
    return left + t * t * (3. - 2. * t) * (controls[(index + 1) % 6] - left)


def focus_j(table, hue, offsets, white):
    """Adjust the physical cusp by a periodic percentage."""
    base = np.interp(np.asarray(hue) % 360., *table)
    u = direct_focus_j(hue, offsets) / 100.
    left = (1. + u) * base
    right = (1. - u) * (white - base)
    return white * (left / (left + right))


def focus_slope(height, chroma, focus, maximum, distance, shadow, highlight, white):
    """Independent float64 solve for the neutral intercept's distance from focus."""
    def axis(level):
        safe = np.where((level > 0.) & (level < white), level, shadow)
        return np.where(safe < shadow, 2. * shadow - shadow**2 / safe,
                        np.where(safe > highlight, 2. * highlight - white
                                 + (white - highlight)**2 / (white - safe), safe))

    # Scale distances by q to represent both infinite focus intercepts.
    q = np.minimum(1., np.minimum(focus / shadow, (white - focus) / (white - highlight)))
    p = np.where(focus <= 0., -shadow, np.where(focus >= white, white - highlight, q * axis(focus)))
    x = q * axis(height) - p
    width = q * (54. * distance)
    # d = q |I - Y(F)| solves d² + (width + q S C - |x|) d - width |x| = 0.
    b = width + q * maximum * chroma - np.abs(x)
    root = np.hypot(b, 2. * np.sqrt(width * np.abs(x)))
    d = np.where(b >= 0., 2. * width * np.abs(x) / np.where(b >= 0., b + root, 1.),
                 .5 * (root - b))
    m = maximum * np.copysign(d / (width + d), x)
    return np.where((height > 0.) & (height < white), m, 0.)
