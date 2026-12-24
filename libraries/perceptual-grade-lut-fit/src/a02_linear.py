"""The Linear source-white polygon and fixed D65 directional anchors."""

import math

from color_tools.color_core.linear import CAT16, D65, REC709, cat16, mv, xy, xyz
from . import a02_spec


PARAM_NAMES = a02_spec.CONTROL_NAMES[:9]
LIMITS = {r["name"]: (r["min"], r["max"]) for r in a02_spec.controls() if r["name"] in PARAM_NAMES}
DEFAULTS = tuple(a02_spec.DEFAULTS[name] for name in PARAM_NAMES)


# CAT16 adaptation is similar to diag(destination_cones/source_cones).
# Requiring each source cone to be positive keeps every adaptation eigenvalue
# positive. The margin is perpendicular distance in xy from each zero-cone
# line. y has its own positive floor to keep normalized XYZ finite.
WHITE_MARGIN = .002
WHITE_Y_MIN = .002
WHITE_PLANES = ((1., 0., 0.), (-1., 0., .9),
                (0., 1., -WHITE_Y_MIN), (0., -1., .9)) + tuple(
    (row[0]-row[2], row[1]-row[2],
     row[2]-WHITE_MARGIN*math.hypot(row[0]-row[2], row[1]-row[2]))
    for row in CAT16)


def _white_polygon():
    polygon = [(0., WHITE_Y_MIN), (.9, WHITE_Y_MIN), (.9, .9), (0., .9)]
    for a, b, c in WHITE_PLANES[4:]:
        result = []
        for p, q in zip(polygon, polygon[1:]+polygon[:1]):
            fp, fq = a*p[0]+b*p[1]+c, a*q[0]+b*q[1]+c
            if fp >= 0:
                result.append(p)
            if (fp >= 0) != (fq >= 0):
                t = fp/(fp-fq)
                result.append(tuple(p[i]+t*(q[i]-p[i]) for i in (0, 1)))
        polygon = result
    return tuple(polygon)


WHITE_POLYGON = _white_polygon()


def safe_source_white(point):
    """Closest admissible xy, shared by diagram drags and the math kernel."""
    if not all(math.isfinite(v) for v in point):
        raise ValueError('Non-finite correction parameter.')
    x, y = (min(.9, max(0., float(v))) for v in point)
    if all(a*x+b*y+c >= 0 for a, b, c in WHITE_PLANES):
        return (x, y)
    candidates = []
    for p, q in zip(WHITE_POLYGON, WHITE_POLYGON[1:]+WHITE_POLYGON[:1]):
        dx, dy = q[0]-p[0], q[1]-p[1]
        t = min(1., max(0., ((x-p[0])*dx+(y-p[1])*dy)/(dx*dx+dy*dy)))
        candidates.append((p[0]+t*dx, p[1]+t*dy))
    return min(candidates, key=lambda p: (x-p[0])**2+(y-p[1])**2)


def references():
    """30% of the adapted Rec.709 red and blue xy displacements about D65."""
    cat = cat16(D65, D65)
    anchors = [xy(mv(cat, xyz(REC709[i]))) for i in (0, 2)]
    return tuple(tuple(w + .3 * (v - w) for w, v in zip(D65, p, strict=True)) for p in anchors)
