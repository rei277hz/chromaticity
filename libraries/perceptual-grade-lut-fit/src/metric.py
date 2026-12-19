"""Revised relative modCAM16 UCS on signed XYZ D65 and display-linear Rec.709."""

import colour
import jax.numpy as jnp
import numpy as np

from color_tools.color_core.linear import CAT16
from color_tools.perceptual_grade_reference.appearance import response_constants, viewing
from color_tools.perceptual_grade_reference.responses import GAMMA
from .linear import REC709_TO_XYZ_D65, WHITE_XYZ
from .xyz import VIEWING_REFERENCE


# Display RGB (1, 1, 1) is the adopted white. Use Grade's 20.3 cd/m²
# adapting luminance, Dark surround, 10% background, and full adaptation.
_FL, _AW = response_constants(VIEWING_REFERENCE)
_CAT = np.asarray(CAT16)
_XYZ_CONES = _CAT / (_CAT @ WHITE_XYZ)[:, None]
_CONES = (_CAT @ REC709_TO_XYZ_D65) / (_CAT @ WHITE_XYZ)[:, None]


def _eccentricity(cos, sin):
    """Hellwig's four hue harmonics from a Cartesian unit vector."""
    cos2, sin2 = cos * cos - sin * sin, 2. * cos * sin
    cos3, sin3 = cos2 * cos - sin2 * sin, sin2 * cos + cos2 * sin
    cos4, sin4 = cos2 * cos2 - sin2 * sin2, 2. * cos2 * sin2
    return (1. - .0582 * cos - .0258 * cos2 - .1347 * cos3 + .0289 * cos4
            - .1475 * sin - .0308 * sin2 + .0385 * sin3 + .0096 * sin4)


def _ucs_chroma(u, v):
    magnitude2 = u * u + v * v
    chromatic = magnitude2 > 0.
    radius = jnp.sqrt(jnp.where(chromatic, magnitude2, 1.))
    cos = jnp.where(chromatic, u / radius, 1.)
    sin = jnp.where(chromatic, v / radius, 0.)
    factor = (1204. / _AW) * _eccentricity(cos, sin)
    t = .098 * factor * radius
    gain = 2.4 * factor * jnp.where(chromatic, jnp.log1p(t) / t, 1.)

    # At zero chroma, e(h)*(u,v) has direction-dependent derivatives.
    # Choose the limiting Jacobian from hue zero. Its off-diagonal term
    # is e'(0), the weighted sum of the four sine coefficients above.
    e_prime_zero = -.1475 - 2 * .0308 + 3 * .0385 + 4 * .0096
    neutral_cross = (2.4 * 1204. / _AW * e_prime_zero) * v
    return gain * u + jnp.where(chromatic, 0., neutral_cross), gain * v


def ucs(display_linear_rec709):
    """Map (..., 3) display-linear RGB to J′a′b′, preserving neutral-axis gradients."""
    rgb = jnp.asarray(display_linear_rec709, dtype=jnp.float64)
    # Difference coordinates keep equal-channel display RGB exactly neutral.
    gray = rgb[..., 1:2]
    cones = gray + (rgb - gray) @ _CONES.T
    return _from_cones(cones)


def xyz_ucs(xyz):
    """Use the physical CAT16 response, with D65 grays on the neutral axis."""
    xyz = jnp.asarray(xyz, dtype=jnp.float64)
    y = xyz[..., 1:2]
    return _from_cones(y + (xyz - y * WHITE_XYZ) @ _XYZ_CONES.T)


def _from_cones(cones):
    nonzero = cones != 0.
    power = (_FL * jnp.where(nonzero, jnp.abs(cones), 1.)) ** .42
    responses = jnp.sign(cones) * 400. * power / (27.13 + power)
    r, g, b = jnp.moveaxis(responses, -1, 0)
    achromatic = (2. * r + g + .05 * b) / _AW
    # At clipped black use zero sensitivity for the power response. Its
    # ordinary power derivative is singular at zero.
    j = jnp.sign(achromatic) * 100. * jnp.where(
        achromatic != 0., jnp.abs(achromatic), 1.
    ) ** GAMMA
    a_prime, b_prime = _ucs_chroma((r - g) + (b - g) / 11., ((r - b) + (g - b)) / 9.)
    return jnp.stack((1.7 * j / (1. + .007 * jnp.abs(j)), a_prime, b_prime), axis=-1)


def reference_ucs(display_linear_rec709):
    """Independent Colour XYZ→Hellwig2022 evaluation plus the published UCS compression."""
    xyz = np.asarray(display_linear_rec709, dtype=np.float64) @ REC709_TO_XYZ_D65.T
    cam = colour.XYZ_to_Hellwig2022(xyz * 100., **viewing(WHITE_XYZ, VIEWING_REFERENCE),
                                    compute_H=False)
    j_prime = 1.7 * cam.J / (1. + .007 * cam.J)
    c_prime = (2.4 / .098) * np.log1p(.098 * cam.C)
    hue = np.deg2rad(cam.h)
    return np.stack((j_prime, c_prime * np.cos(hue), c_prime * np.sin(hue)), axis=-1)
