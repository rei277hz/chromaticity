"""Attribute paired UCS errors to the same frozen A02 input colors."""
import numpy as np

from .b25_saturation_diagnostics import saturation


SATURATION = (0., .03, .05, .1, .15, .2, .25, .3, .4, .5, .7, .9, 1.)
LIGHTNESS = (0., 10., 25., 50., 80., 100., 150.)
HUES = ("Neutral", "Red", "Yellow", "Green", "Cyan", "Blue", "Magenta")
HISTOGRAM = np.linspace(0., 1., 51)
JOINT_MODELS = ("a02", "b25", "lgg", "projected_fixed", "no_compression", "no_follow")
JOINT_J = (25., 50., 80.)
JOINT_Q = (.25, .5, .7, .9)


def _labels(edges):
    return [f"{a:g}–{b:g}" for a, b in zip(edges, edges[1:])]


def _axes(q, ja, hue, onset):
    yield "onset", [f"q ≤ {onset:.4f}", f"q > {onset:.4f}"], (q > onset).astype(int)
    # Half-open bins, except that the final saturation bin includes the rim.
    # The zero-lightness seam has its own bin, including black.
    yield "saturation", _labels(SATURATION), np.searchsorted(SATURATION[1:-1], q, side="right")
    levels = np.searchsorted(LIGHTNESS[1:], ja, side="right")
    yield "lightness", ["<0", "=0", *_labels(LIGHTNESS), "≥150"], np.where(ja > 0., levels + 2, ja == 0.)
    # Modulo can round a small negative angle up to exactly 360 degrees.
    sector = np.where(q == 0., 0, 1 + np.minimum(5, (hue / 60.).astype(int)))
    yield "hue", HUES, sector
    # Coarse intersections locate a small group even if it cuts across all three marginals.
    j, s = JOINT_J, JOINT_Q
    labels = [(a, b, h) for a in ("<25", *_labels(j), "≥80") for b in ("<0.25", *_labels(s), "≥0.9")
              for h in HUES]
    index = np.ravel_multi_index((np.searchsorted(j, ja, side="right"),
                                  np.searchsorted(s, q, side="right"), sector), (len(j) + 1, len(s) + 1, len(HUES)))
    yield "joint", labels, index


def _entry(value, reference, baseline):
    """Bin deltas use the full split denominator so they add to the score change."""
    light, chroma = map(float, value)
    dj, dc = map(float, value - reference)
    return dict(mse=light + chroma, lightness=light, chromatic=chroma,
                delta=dj + dc, delta_lightness=dj, delta_chromatic=dc, percent=100. * (dj + dc) / baseline)


def _tails(delta, reference, weights, q, ja, hue):
    """Rank the largest weighted differences independent of which grade wins."""
    baseline = float(reference.sum())
    absolute = np.abs(delta)
    size = float(absolute.sum())
    order = np.argsort(-absolute, kind="stable")[:100]
    i = order[0]
    result = dict(peak=None)
    if size > 0.:
        result["peak"] = dict(q=float(q[i]), ja=float(ja[i]), hue=float(hue[i]) if q[i] else None,
                              mass=float(weights[i]), delta=float(delta[i]), percent=100. * float(delta[i]) / baseline)
    for count in (1, 10, 100):
        sel = order[:count]
        change = float(delta[sel].sum())
        keep = np.ones(len(weights), dtype=bool)
        keep[sel] = False
        rest = float(reference[keep].sum())
        result[f"top_{count}"] = dict(
            count=len(sel), mass=float(weights[sel].sum()),
            absolute_share=float(absolute[sel].sum()) / size if size else 0.,
            delta=change, percent=100. * change / baseline,
            remaining_percent=100. * float(delta[keep].sum()) / rest if rest else None,
        )
    return result


def score(before, target, outputs, weights, *, onset):
    """Use a common photo-positive split and A02's original pre-S coordinates.

    Every bin holds an unconditional contribution, including empty bins.
    Chromatic MSE includes both opponent coordinates, hence also hue error.
    """
    if not 0. <= onset <= 1.:
        raise ValueError("Expected A02 compression onset on the normalized input axis")
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 1 or not len(weights) or not np.all(np.isfinite(weights) & (weights > 0.))
            or not np.isfinite(weights.sum())):
        raise ValueError("Expected a nonempty split with positive finite photo weights")
    weights = weights / weights.sum()

    def rows(values):
        a = np.asarray(values, dtype=float)
        if a.shape != (len(weights), 3) or not np.isfinite(a).all():
            raise ValueError("Expected matching finite three-coordinate rows")
        return a

    before, target = rows(before), rows(target)
    q = saturation(before)
    ja = before[:, 0]
    hue = np.degrees(np.arctan2(before[:, 2], before[:, 1])) % 360.
    histogram = dict(edges=HISTOGRAM.tolist(), mass=np.histogram(q, HISTOGRAM, weights=weights)[0].tolist())
    axes = list(_axes(q, ja, hue, onset))
    bins = {}
    for axis, labels, index in axes:
        counts = np.bincount(index, minlength=len(labels))
        mass = np.bincount(index, weights, minlength=len(labels))
        bins[axis] = [dict(label=label, count=int(n), mass=float(w), scores={})
                      for label, n, w in zip(labels, counts, mass, strict=True)]

    def errors(coords):
        squared = weights[:, None] * (rows(coords) - target)**2
        if not np.isfinite(squared).all():
            raise ValueError("Nonfinite weighted error")
        return np.column_stack((squared[:, 0], squared[:, 1] + squared[:, 2]))

    def grouped(error, axis, index):
        return np.column_stack([np.bincount(index, v, minlength=len(bins[axis])) for v in error.T])

    if "a02" not in outputs:
        raise ValueError("Expected A02 as the error reference")
    reference = errors(outputs["a02"])
    reference_bins = {axis: grouped(reference, axis, index) for axis, _, index in axes}
    sums = reference.sum(axis=0)
    baseline = float(sums.sum())
    if not 0. < baseline < np.inf:
        raise ValueError("Relative error requires a positive finite A02 MSE")
    total, tails = {}, {}
    for name, coords in outputs.items():
        error = reference if name == "a02" else errors(coords)
        total[name] = _entry(error.sum(axis=0), sums, baseline)
        tails[name] = _tails((error - reference).sum(axis=1), reference.sum(axis=1), weights, q, ja, hue)
        for axis, _, index in axes:
            if axis == "joint" and name not in JOINT_MODELS:
                continue
            values = grouped(error, axis, index)
            for row, value, ref in zip(bins[axis], values, reference_bins[axis], strict=True):
                row["scores"][name] = _entry(value, ref, baseline)
    joint = []
    for i, row in enumerate(bins.pop("joint")):
        if row["count"]:
            j, s, h = row["label"]
            ja_bin, q_bin = divmod(i // len(HUES), len(JOINT_Q) + 1)
            row.update(label=f"J_A {j} · q {s} · {h}", ja_bin=ja_bin, q_bin=q_bin, hue=h)
            joint.append(row)
    return dict(count=len(weights), effective_samples=float(1. / (weights @ weights)),
                histogram=histogram, bins=bins, joint=joint, total=total, tails=tails)
