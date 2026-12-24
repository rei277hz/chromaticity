"""Independent NumPy replay for the historical Linear fits."""
from dataclasses import dataclass

import colour
import numpy as np

from color_tools.color_core.scaled import Scalar as S, dot
from ..appearance import CAT16


WHITES = {'D65': (.3127, .329)}


@dataclass(frozen=True)
class LinearSettings:
    exposure: float = 0.
    source_xy: tuple = WHITES['D65']
    balance: tuple = (0., 0.)
    spread: tuple = (0., 0.)
    heading: tuple = (0., 0.)


def xyz_from_xy(xy):
    return np.asarray(colour.xy_to_XYZ(np.asarray(xy, dtype=np.float64)), dtype=np.float64)


def adaptation(source, destination, method='CAT16'):
    return np.asarray(colour.adaptation.matrix_chromatic_adaptation_VonKries(
        np.asarray(source), np.asarray(destination), transform=method), dtype=np.float64)


def source_white(point):
    """Project clamped xy onto the independently constructed CAT16-positive polygon."""
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (2,):
        raise ValueError('Source xy must have two components')
    if not np.isfinite(point).all():
        raise ValueError('Source xy must be finite')
    point = np.clip(point, 0, .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=-1)
    planes = np.vstack((np.column_stack((normals, offsets)), [0, 1, -.002]))
    polygon = np.array([[0., 0.], [.9, 0.], [.9, .9], [0., .9]])
    for a, b, c in planes:
        vertices = []
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            fp, fq = a*p[0]+b*p[1]+c, a*q[0]+b*q[1]+c
            if fp >= 0:
                vertices.append(p)
            if (fp >= 0) != (fq >= 0):
                vertices.append(p+fp/(fp-fq)*(q-p))
        polygon = np.array(vertices)
    if np.all(planes[:, :2] @ point+planes[:, 2] >= 0):
        return point
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edges = ends-starts
    t = np.clip(np.sum((point-starts)*edges, axis=-1)/np.sum(edges*edges, axis=-1), 0, 1)
    candidates = starts+t[:, None]*edges
    return candidates[np.argmin(np.sum((candidates-point)**2, axis=-1))]


def linear_matrix(settings, white):
    values = np.array([settings.exposure, *settings.balance, *settings.spread, *settings.heading])
    if not np.isfinite(values).all() or any(len(getattr(settings, name)) != 2 for name in ('balance', 'spread', 'heading')):
        raise ValueError('Linear controls must be finite, with two directional axes')
    source = source_white(settings.source_xy)
    white_xy = np.asarray(colour.XYZ_to_xy(white))
    # I + a change makes equal whites exactly I, without a tolerance boundary.
    ratios = (CAT16 @ white)/(CAT16 @ xyz_from_xy(source))
    cat = np.eye(3)+np.linalg.inv(CAT16) @ np.diag(ratios-1) @ CAT16
    if np.any(values[1:] != 0):
        primaries = np.array([[.64, .33], [.15, .06]])
        anchors = colour.XYZ_to_xy(xyz_from_xy(primaries) @ adaptation(xyz_from_xy(WHITES['D65']), white).T)
        anchors = white_xy+.3*(anchors-white_xy)
        targets = []
        for xy, balance, spread, heading in zip(anchors, settings.balance, settings.spread, settings.heading):
            angle = np.deg2rad(float(np.remainder(heading, 360)))
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            direction = rotation @ (xy-white_xy)
            point = [S(v)+(1+S(spread)/100)*d for v, d in zip(white_xy, direction)]
            point[1] = max(S(.01), point[1])
            gain = (-S(balance)).exp2()
            targets.append([point[0]/point[1]*gain, gain, (1-point[0]-point[1])/point[1]*gain])
        basis = np.column_stack((white, xyz_from_xy(anchors).T))
        target = np.column_stack((white, np.asarray(targets, dtype=object).T))
        inverse = np.linalg.inv(basis)
        change = [[S(target[i, j])-basis[i, j] for j in range(3)] for i in range(3)]
        directional = [[dot(row, inverse[:, j])+(1. if i == j else 0.)
                        for j in range(3)] for i, row in enumerate(change)]
    else:
        directional = np.eye(3)
    gain = S(settings.exposure).exp2()
    matrix = [[gain*dot(row, cat[:, j]) for j in range(3)] for row in directional]
    if all(abs(v) <= S(np.finfo(np.float64).max) and (not v or v.e >= -1021) for row in matrix for v in row):
        return np.array([[float(v) for v in row] for row in matrix])
    return np.asarray(matrix, dtype=object)
