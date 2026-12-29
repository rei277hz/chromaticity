"""Cineon input preparation and the nine-slider D65 Linear stage."""
from typing import NamedTuple

import numpy as np
import jax.numpy as jnp
from colour.models import log_decoding_Cineon

from color_tools.color_core import linear as color
from . import a02_linear as controls
from .history import linear as reference


NAMES = controls.PARAM_NAMES
LOWER, UPPER = np.asarray([controls.LIMITS[name] for name in NAMES]).T
DEFAULTS = np.asarray(controls.DEFAULTS)

REC709_TO_XYZ_D65 = np.asarray(color.rgb_to_xyz("Linear Rec.709"))
AP1_TO_XYZ_D65 = np.asarray(color.bradford(color.ACES_WHITE, color.D65)) @ color.rgb_to_xyz("ACEScg")
XYZ_D65_TO_AP1 = np.linalg.inv(AP1_TO_XYZ_D65)

WHITE_XY = np.asarray(color.D65)
WHITE_XYZ = np.asarray(color.xyz(color.D65))
_CAT = np.asarray(color.CAT16)
_WHITE_CONES = _CAT @ WHITE_XYZ
_INV_CAT = np.asarray(color.ICAT16)


def axis_basis(references):
    """Prepare the fixed xy references and their unit-Y XYZ basis for a design."""
    anchors = np.asarray(references)
    basis = np.stack([WHITE_XYZ, *(color.xyz(anchor) for anchor in anchors)], axis=1)
    return anchors, basis, np.linalg.inv(basis)


class OpponentAxes(NamedTuple):
    basis: np.ndarray
    inverse: np.ndarray
    quarter_turns: np.ndarray


def opponent_axes(references):
    """Prepare constant-Y axes once, outside the differentiated matrix construction."""
    anchors, turns = zip(*references, strict=True)
    basis = np.column_stack((WHITE_XYZ, *anchors))
    return OpponentAxes(basis, np.linalg.inv(basis), np.asarray(turns))


# Archived designs retain their original 30% reference displacement.
DEFAULT_AXES = axis_basis(controls.references())
_ANCHORS = DEFAULT_AXES[0]

# The DCTL generator consumes these same polygon vertices and half-planes.
_VERTICES = np.asarray(controls.WHITE_POLYGON)
_EDGES = np.roll(_VERTICES, -1, axis=0) - _VERTICES
_EDGE_LENGTH2 = np.sum(_EDGES**2, axis=1)
_PLANES = np.asarray(controls.WHITE_PLANES)
_X_MIN = np.min(_VERTICES[:, 0])
_X_MAX = np.max(_VERTICES[:, 0])


def _y_limit_lines(planes):
    # For each a*x + b*y + c >= 0, write the boundary as y = slope*x + offset.
    return -planes[:, [0, 2]] / planes[:, 1, None]


_LOW_LINES = _y_limit_lines(_PLANES[_PLANES[:, 1] > 0])
_HIGH_LINES = _y_limit_lines(_PLANES[_PLANES[:, 1] < 0])


def cineon_to_ap1(code):
    """Recover the scene ACEScg input of native Cineon/Rec.709 LUT coordinates."""
    rec709 = log_decoding_Cineon(np.asarray(code, dtype=np.float64))
    return rec709 @ (XYZ_D65_TO_AP1 @ REC709_TO_XYZ_D65).T


def from_unit(z):
    """Map nine unit-box coordinates onto the full effective slider domain."""
    z = jnp.asarray(z, dtype=jnp.float64)
    x = _X_MIN + z[1] * (_X_MAX - _X_MIN)
    ymin = jnp.max(_LOW_LINES[:, 0] * x + _LOW_LINES[:, 1])
    ymax = jnp.min(_HIGH_LINES[:, 0] * x + _HIGH_LINES[:, 1])
    values = LOWER + z * (UPPER - LOWER)
    return values.at[1:3].set(jnp.stack([x, ymin + z[2] * (ymax - ymin)]))


def to_unit(theta):
    """Inverse for feasible whites. Map raw projected sliders to the same effective white."""
    theta = np.asarray(theta, dtype=np.float64)
    z = (theta - LOWER) / (UPPER - LOWER)
    x, y = controls.safe_source_white(theta[1:3])
    ymin = np.max(_LOW_LINES[:, 0] * x + _LOW_LINES[:, 1])
    ymax = np.min(_HIGH_LINES[:, 0] * x + _HIGH_LINES[:, 1])
    z[1] = (x - _X_MIN) / (_X_MAX - _X_MIN)
    z[2] = (y - ymin) / (ymax - ymin) if ymax > ymin else 0.
    return np.clip(z, 0., 1.)


def _source_white(xy):
    xy = jnp.clip(xy, LOWER[1:3], UPPER[1:3])
    feasible = jnp.all(_PLANES[:, :2] @ xy + _PLANES[:, 2] >= 0.)
    t = jnp.clip(jnp.sum((xy - _VERTICES) * _EDGES, axis=1) / _EDGE_LENGTH2, 0., 1.)
    nearest = _VERTICES + t[:, None] * _EDGES
    closest = jnp.argmin(jnp.sum((nearest - xy)**2, axis=1))
    return jnp.where(feasible, xy, nearest[closest])


def _xyz(x, y):
    return jnp.stack((x / y, jnp.ones_like(x), (1. - x - y) / y), axis=-1)


def linear_matrix(theta, axes=DEFAULT_AXES):
    """Return the XYZ-D65 correction matrix for nine native DCTL sliders."""
    theta = jnp.asarray(theta, dtype=jnp.float64)
    source = _xyz(*_source_white(theta[1:3]))
    ratios = _WHITE_CONES / (_CAT @ source)
    cat = jnp.eye(3) + (_INV_CAT * (ratios - 1.)) @ _CAT

    # The directional formula has six nonzero partials at reset. Evaluating
    # it there also gives the gradients of the DCTL's identity fast path.
    angle = jnp.deg2rad(theta[7:9])
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    spread = 1. + theta[5:7, None] / 100.
    if isinstance(axes, OpponentAxes):
        basis, inv_basis, turns = axes
        offsets = basis[:, 1:].T - WHITE_XYZ
        direction = cos[:, None] * offsets + sin[:, None] * turns
        targets = WHITE_XYZ + spread * direction
    else:
        # Historical studies rotate interpolated chromaticities in CIE xy.
        anchors, basis, inv_basis = axes
        dx, dy = (anchors - WHITE_XY).T
        direction = jnp.stack((cos * dx - sin * dy, sin * dx + cos * dy), axis=1)
        target_xy = WHITE_XY + spread * direction
        targets = _xyz(target_xy[:, 0], jnp.maximum(target_xy[:, 1], .01))
    targets *= jnp.exp2(-theta[3:5, None])
    delta = targets.T - basis[:, 1:]
    directional = jnp.eye(3) + delta @ inv_basis[1:, :]
    return jnp.exp2(theta[0]) * (directional @ cat)


def ap1_matrix(theta, axes):
    return XYZ_D65_TO_AP1 @ linear_matrix(theta[:9], axes) @ AP1_TO_XYZ_D65


def reference_matrix(theta):
    """Compute the independent NumPy reference matrix for replay."""
    theta = np.asarray(theta, dtype=np.float64)
    settings = reference.LinearSettings(exposure=theta[0], source_xy=tuple(theta[1:3]),
                                        balance=tuple(theta[3:5]), spread=tuple(theta[5:7]),
                                        heading=tuple(theta[7:9]))
    return reference.linear_matrix(settings, WHITE_XYZ)
