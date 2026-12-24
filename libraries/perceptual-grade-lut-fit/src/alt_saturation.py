"""Zero-, one- and two-control radial Saturation laws before chroma compression."""
import jax.numpy as jnp

from . import control_appearance as prior, stages


A, P = prior.CONTRAST, prior.PIVOT
_BASE = prior.Design("extended-strength", "stronger")
_FIXED = {f"sat-fixed-{i:02d}": i / 100. for i in (2, 5, 10, 25, 50, 75)}
OPTIONS = {
    "sat-none": ("contrast", "No saturation controls", "Pass chroma directly to the next stage.", -4),
    **{key: ("contrast", f"Pivot {s:.2f}", f"Keep Saturation Contrast and fix its compressed pivot at {s:.2f}.", -1)
       for key, s in _FIXED.items()},
    "sat-low": ("contrast", "Muted only", "Adjust the near-neutral slope below 0.50 and leave vivid colors alone.", 1),
    "sat-high": ("contrast", "Vivid only", "Adjust the high-chroma slope above 0.50 and leave muted colors alone.", 1),
    "sat-gain": ("contrast", "Global saturation", "Scale chroma uniformly by up to two stops in either direction.", -3),
    "sat-dual": ("contrast", "Muted and vivid slopes",
                 "Tune both end slopes independently while keeping the 0.50 crossing and its unit tangent fixed.", 2),
    "sat-gain-contrast": ("contrast", "Gain and contrast",
                          "Apply Contrast about 0.50, followed by a global saturation gain.", 0),
    "sat-gain-low": ("contrast", "Gain and muted slope",
                     "Adjust the near-neutral slope below 0.50, then scale all chroma.", 1),
    "sat-gain-high": ("contrast", "Gain and vivid slope",
                      "Adjust the high-chroma slope above 0.50, then scale all chroma.", 1),
    "sat-smooth-fixed": ("contrast", "Smooth contrast at 0.50",
                         "Use the smooth rational contrast with a fixed 0.50 pivot.", -1),
}
INITIAL = tuple((key,) for key in OPTIONS)
DIAGNOSTIC = ()
_STOPS = {
    "sat-gain": {A: "saturation_stops"},
    "sat-low": {A: "muted_stops"},
    "sat-high": {A: "vivid_stops"},
    "sat-dual": {A: "muted_stops", P: "vivid_stops"},
    "sat-gain-contrast": {P: "saturation_stops"},
    "sat-gain-low": {A: "muted_stops", P: "saturation_stops"},
    "sat-gain-high": {A: "vivid_stops", P: "saturation_stops"},
}


def compatible(options):
    return sum(k in OPTIONS for k in options) <= 1


def _law(options):
    return next((k for k in options if k in OPTIONS), None)


def pivot(options, theta):
    key = _law(options)
    # Identity and uniform gain have no crossing. Probe the same radius as
    # the one-sided adjustments to keep the signed stress grid comparable.
    return float(theta[P]) if key is None else _FIXED.get(key, .5)


def configure(options, names, reset, active):
    key = _law(options)
    if key is None:
        return
    sliders = _STOPS.get(key, {})
    if key == "sat-none":
        active[A] = False
    if P not in sliders:
        active[P] = False
        reset[P] = _FIXED.get(key, .5)
    for index, label in sliders.items():
        names[index] = label
        reset[index] = 0.


def start(options, z, origin):
    key = _law(options)
    if key is None:
        return
    sliders = _STOPS.get(key, {})
    if key == "sat-none":
        z[A] = _BASE.origin[A]
    if P not in sliders:
        z[P] = _BASE.origin[P]
    if A in sliders:
        # Match the baseline endpoints and center. A higher contrast reduces
        # the near-neutral slope and increases the high-chroma slope.
        center = _BASE.origin[A]
        delta = z[A] - center
        direction = -1. if sliders[A] == "muted_stops" else 1.
        z[A] = .5 + .5 * direction * delta / (center if delta < 0. else 1. - center)


def decode(options, z, theta):
    for index in _STOPS.get(_law(options), ()):
        theta = theta.at[index].set(4. * z[index] - 2.)
    return theta


def _end_gain(c, p, low, high, inverse):
    # For t=C/P below the crossing, use a rational quadratic from 0 to 1
    # with endpoint derivatives b and 1. Reflect by reciprocal radius above
    # the crossing. Positive b makes both branches strictly increasing.
    below = c < p
    t = jnp.minimum(c, p) / stages._denominator(jnp.maximum(c, p))
    b = jnp.where(below, low, 1. / high)
    if inverse:
        # The conjugate quadratic root leaves a finite gain at t=0.
        k = 1. + (b - 1.) * (1. - t)
        ratio = 2. / (k + jnp.sqrt((k - 2. * t)**2 + 4. * t * (1. - t)))
    else:
        ratio = (1. + (b - 1.) * (1. - t)) / (1. + (b - 1.) * t * (1. - t))
    return jnp.where(below, ratio, 1. / ratio)


def radial(options, theta, points, *, inverse=False, pivot=.5):
    key = _law(options)
    if key is None:
        return prior.radial(points, theta, _BASE, inverse=inverse)
    if key == "sat-none":
        return points
    height, ab = jnp.abs(points[..., 0]), points[..., 1:]
    a = theta[A]
    if key == "sat-gain":
        gain = jnp.exp2(-a if inverse else a)
    else:
        global_gain = jnp.exp2(theta[P]) if key.startswith("sat-gain-") else 1.
        if inverse:
            ab = ab / global_gain
        position = _FIXED.get(key, pivot)
        if key in _FIXED or key == "sat-gain-contrast":
            _, gain = stages._contrast(height, ab, 1. / a if inverse else a, position)
        else:
            p = height * stages._decode_saturation(position)
            c = stages._chroma(ab)
            if key == "sat-smooth-fixed":
                gain = prior._smooth_gain(c, p * a, 1. / a, a, inverse=inverse)
            else:
                low = jnp.exp2(a) if key in ("sat-low", "sat-gain-low", "sat-dual") else 1.
                high = (jnp.exp2(theta[P]) if key == "sat-dual" else
                        jnp.exp2(a) if key in ("sat-high", "sat-gain-high") else 1.)
                gain = _end_gain(c, p, low, high, inverse)
        if not inverse:
            gain *= global_gain
    return jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1)
