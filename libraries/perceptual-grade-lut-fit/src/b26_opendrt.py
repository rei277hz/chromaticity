# SPDX-License-Identifier: GPL-3.0-only
"""Differentiable OpenDRT v1.1.0 Standard for the 100-nit Rec.1886 view.

Adapted for JAX from Jed Smith's OpenDRT v1.1.0 (GPLv3)
https://github.com/jedypod/open-display-transform/releases/tag/v1.1.0
Only the linear ACEScg input and Standard SDR path are evaluated. The
fitter measures display light immediately before the 1/2.4 encoding.
"""
import math

import jax.numpy as jnp
import numpy as np


# The release uses CAT02 for the input adaptation and D65 creative white.
_AP1_XYZ = np.array([
    [.652418717671913, .127179925537538, .170857283842220],
    [.268064059194271, .672464478992618, .059471461813111],
    [-.005469928510498, .005182799976975, 1.089344879293401],
])
_P3_XYZ = np.array([
    [.486570948648216, .265667693169093, .198217285234362],
    [.228974564069749, .691738521836506, .079286914093745],
    [0., .045113381858903, 1.043944368900976],
])
_XYZ_709 = np.array([
    [3.240969941904523, -1.537383177570094, -.498610760293004],
    [-.969243636280880, 1.875967501507720, .041555057407176],
    [.055630079696994, -.203976958888976, 1.056971514242878],
])
_AP1_P3 = np.linalg.solve(_P3_XYZ, _AP1_XYZ)
_P3_709 = _XYZ_709 @ _P3_XYZ
_WEIGHTS = np.array([.25, .20, .55])
_SOFTNESS = np.array([.06, .08, .06])


def _undo_toe(y):
    return (y + math.sqrt(y * (y + 4. * .003))) / 2.


# Constrain middle gray and peak before the dim-surround adjustment.
_GRAY = _undo_toe(.1)
_SCALE = .185 * (_GRAY ** (-1. / 1.66) - 1.)
_PEAK = _undo_toe((1. + _SCALE / 128.) ** 1.66)
_TONE_SCALE = .185 * ((_GRAY / _PEAK) ** (-1. / 1.66) - 1.)
_PURITY_SCALE = .185 * (.1 ** (-1. / 1.66) - 1.)
_POWER = 1.66 / 1.05


def _power(x, exponent):
    """Choose zero sensitivity at zero for fractional powers and vector lengths."""
    positive = x > 0.
    return jnp.where(positive, jnp.where(positive, x, 1.) ** exponent, 0.)


def _opponent(rgb):
    r, g, b = jnp.moveaxis(rgb, -1, 0)
    x, y = r - b, g - .5 * (r + b)
    return x, y, _power(x * x + y * y, .5)


def _window(hue, center, width=.66):
    # fmod retains negative remainders in the original hue windows.
    delta = jnp.fmod(hue - center + math.pi, math.tau) - math.pi
    return jnp.exp(-delta * delta / width)


def display_linear(rgb):
    """Convert signed scene-linear AP1 (..., 3) to display-linear Rec.709."""
    p3 = jnp.asarray(rgb, dtype=jnp.float64) @ _AP1_P3.T
    space = .65 * p3 + .35 * (p3 @ _WEIGHTS)[..., None] + .005
    norm = _power(jnp.mean(space * space, axis=-1), .5)
    ratio = space / jnp.where(norm > 0., norm, 1.)[..., None]
    x, y, radius = _opponent(ratio)
    distance = .5 * radius
    distance = 1.25 * distance**2 / (distance + .25)
    hue = jnp.fmod(jnp.arctan2(x, jnp.where(radius > 0., y, 1.)) + math.pi + 1.10714931, math.tau)
    red, green, blue = _window(hue, .1), _window(hue, 4.3), _window(hue, 2.3)
    shift_red, shift_blue = _window(hue, -.4), _window(hue, 2.5)

    # Brilliance precedes both hyperbolic curves. At 100 nits the two
    # auxiliary purity curves in the DCTL coincide.
    brilliance = -2.5 * red - 1.5 * (green + blue)
    norm *= jnp.exp2(brilliance * distance ** (1. / .35) * _power(norm / (norm + 1.), .5))
    tone = (norm / (norm + _TONE_SCALE)) ** _POWER
    t = (norm / (norm + _PURITY_SCALE)) ** _POWER
    complement = 1. - t

    # Red hue contrast, then the combined RGB and cyan shifts.
    contrast = (complement * (1. - distance) + distance * t) * distance * red
    factor = 1. + contrast * (1. - 2. * complement ** (1. / .3))
    sr = distance * (.6 * shift_red * t ** (1. / .6) - .25 * _window(hue, 3.3, .5) * complement)
    sg, sb = -.35 * green * distance * t, -.66 * shift_blue * distance * t
    r, g, b = jnp.moveaxis(ratio, -1, 0)
    ratio = jnp.stack((r + sb - sg, g * factor + sr - sb, b * factor + sg - sr), axis=-1)

    low = 1. + 4. * complement * (.25 + .5 * shift_red + .1 * shift_blue)
    high = (1. - .5 * distance * shift_red) * (1. - .25 * distance)
    purity = _power(1. - _power(t, low), high)
    purity *= 1. + .4 * jnp.exp(-4. * distance**2) * complement**4
    purity *= 1. - .8 * jnp.exp(-5. * distance**2) * _power(t, 1. / 1.4)
    ratio = 1. + purity[..., None] * (ratio - 1.)
    p3 = (ratio - .35 * (ratio @ _WEIGHTS)[..., None]) / .65
    display = p3 @ _P3_709.T

    # Post-brilliance and the release's piecewise low-purity soft clip.
    post = .25 * _opponent(display)[2]
    post = 1.1 * post**2 / (post + .1)
    stops = -.5 - distance * (1.25 * (red + green) + .25 * blue)
    display *= jnp.exp2(stops * post * tone)[..., None]
    soft = _SOFTNESS * jnp.logaddexp(0., display / _SOFTNESS)
    display = jnp.where(display > 10. * _SOFTNESS, display, soft)
    level = tone * _PEAK
    result = display * (level**2 / (level + .003))[..., None]
    return jnp.where(result >= 1., 1., jnp.where(result <= 0., 0., result))
