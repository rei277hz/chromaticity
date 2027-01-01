"""Cyclic differences and local scale refinement, independent of the renderer."""
import numpy as np

STEP = .05
HUES = np.arange(7200) * STEP
NITS = (.01, .1, 1., 3.65, 36.54, 203., 1000., 10000.)
RADII = (.10, .25, .50, 1., 2., 8., 32.)


def lengths(vector):
    return np.linalg.norm(vector, axis=-1)


def differences(values):
    """One sample per hue with a cyclic seam. Use vectors, including for second differences."""
    d = np.roll(values, -1, axis=-2) - values
    return lengths(d), lengths(d - np.roll(d, 1, axis=-2))


def witness(values):
    i = int(np.argmax(values))
    return dict(peak=float(values[i]), hue=float(HUES[i]))


def refine(evaluate, hue, floor=1.e-11, spacing=STEP):
    """Follow the local peak in second difference over successively finer samples.

    In the ideal limit, a value jump has order 0, a slope break order 1
    and smooth curvature order 2. Finite samples give indications only.
    """
    half = spacing * 2
    levels = []
    for _ in range(5):
        x = hue + np.linspace(-half, half, 9)
        step = half / 4.
        y = evaluate(x % 360.)
        d = np.diff(y, axis=0)
        dd = lengths(np.diff(d, axis=0))
        i = int(np.argmax(dd))
        hue = float(x[i + 1])
        levels.append(dict(degrees=step, hue=hue % 360., step=float(lengths(d).max()),
                           second=float(dd[i]), left_slope=(d[i] / step).tolist(),
                           right_slope=(d[i + 1] / step).tolist()))
        half = step
    usable = [r for r in levels if r["second"] > floor]
    order = None
    kind = "below resolution"
    if len(usable) >= 3:
        lo, hi = usable[0], usable[-1]
        order = float(np.log(lo["second"] / hi["second"]) / np.log(lo["degrees"] / hi["degrees"]))
        if order < .45 and hi["step"] > 8 * floor:
            kind = "persistent step candidate"
        elif .65 <= order <= 1.35:
            kind = "slope break candidate"
        elif order >= 1.6:
            kind = "smooth at measured scales"
        else:
            kind = "unresolved"
    return dict(kind=kind, order=order, levels=levels)
