"""Admissible whites and directional references for PG 0.1's Linear controls."""
from color_tools.color_core import linear as color
from . import pg01_spec as spec
from .a02_linear import WHITE_PLANES, WHITE_POLYGON


def references():
    """Return the xy chromaticities of the two 75% Rec.709 bars."""
    red, _, blue = color.REC709
    return red, blue


AXES = spec.linear_axes(color)
