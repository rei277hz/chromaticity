"""Joint exposure and spacing of the two sub-white H–K Tone sources."""
import jax
import jax.numpy as jnp
import numpy as np

from . import alt_tone, alt_tone_checks as checks, control_slope, tone


OPTIONS = {
    "tone-source-gap": ("sources", "Source shift and spacing",
                        "Translate both source positions in EV and vary their gap from 0.125 to 14 EV.", 0),
    "tone-source-fixed": ("sources", "Source shift",
                          "Translate both source positions in EV at their reset separation of 6.5 EV.", 0),
}
DIAGNOSTIC = ()
INITIAL = tuple((key,) for key in OPTIONS)
SHIFT, GAP = 9, 10
RESET_GAP = control_slope.TONE_EV[1] - control_slope.TONE_EV[0]
_CENTER = np.log2(tone.INPUT_WHITE_NITS) + np.mean(control_slope.TONE_EV)
_LOW = np.log2(tone.LOWER[:2]) - _CENTER
_HIGH = np.log2(tone.UPPER[:2]) - _CENTER
# At the darkest permitted midtone, 1/8 EV still clears the native 0.1 J_A
# spacing guard. 14 EV leaves positive travel even near the widest interval.
MIN_GAP, MAX_GAP = .125, 14.


def compatible(options):
    return not options or (len(options) == 1 and options[0] in OPTIONS)


def configure(options, names, reset, active):
    if not options:
        return
    names[SHIFT], names[GAP] = "tone_source_shift_ev", "tone_source_gap_ev"
    reset[SHIFT], reset[GAP] = 0., RESET_GAP
    active[GAP] = "tone-source-gap" in options


def _bounds(gap, xp):
    """Intersect the allowable shifts of both sources at the chosen separation."""
    half = .5 * gap
    return xp.maximum(_LOW[0] + half, _LOW[1] - half), xp.minimum(_HIGH[0] + half, _HIGH[1] - half)


def start(options, z, origin):
    """Keep matched starts in log nits, projecting only onto the new feasible domain."""
    if not options:
        return
    if origin:
        shift, gap = 0., RESET_GAP
    else:
        low, high = tone.LOWER, tone.UPPER
        shadow = low[0] * (high[0] / low[0])**z[SHIFT]
        floor = max(low[1], np.nextafter(shadow, np.inf))
        mid = floor * (high[1] / floor)**z[GAP]
        shift = .5 * np.log2(shadow * mid) - _CENTER
        gap = np.clip(np.log2(mid / shadow), MIN_GAP, MAX_GAP)
    if "tone-source-fixed" in options:
        gap = RESET_GAP
    left, right = _bounds(gap, np)
    z[SHIFT] = np.clip((shift - left) / (right - left), 0., 1.)
    z[GAP] = (gap - MIN_GAP) / (MAX_GAP - MIN_GAP)


def decode(options, z, theta):
    if not options:
        return theta
    gap = RESET_GAP if "tone-source-fixed" in options else MIN_GAP + (MAX_GAP - MIN_GAP) * z[GAP]
    left, right = _bounds(gap, jnp)
    shift = left + z[SHIFT] * (right - left)
    return theta.at[SHIFT].set(shift).at[GAP].set(gap)


def physical(options, theta):
    """Replace the two solver controls with native input nits for Tone and replay."""
    if not options:
        return theta
    theta = jnp.asarray(theta)
    gap = RESET_GAP if "tone-source-fixed" in options else theta[GAP]
    nits = jnp.exp2((_CENTER + theta[SHIFT]) + jnp.array([-.5, .5]) * gap)
    # Correct endpoint roundoff without zeroing the feasible-side derivative.
    exact = jnp.clip(nits, tone.LOWER[:2], tone.UPPER[:2])
    return theta.at[SHIFT:GAP + 1].set(nits + jax.lax.stop_gradient(exact - nits))


def apply(options, theta, points):
    return alt_tone.apply((), physical(options, theta), points)


def screen(options, theta, points):
    report = checks.screen((), physical(options, theta), points)
    if not options:
        return report
    # Convert the two measured source-EV response vectors to their sum
    # (shift) and half-difference (gap) using their exact inner products.
    rms = np.asarray(report["slider_rms_per_ev"])
    cosine = report["slider_cosine"] or 0.
    gram = np.outer(rms, rms) * [[1., cosine], [cosine, 1.]]
    transform = np.array([[1., 1.], [-.5, .5]])
    transformed = transform @ gram @ transform.T
    response = np.sqrt(np.maximum(transformed.diagonal(), 0.))
    editable = "tone-source-gap" in options
    similarity = None
    if editable and response.prod() > 0.:
        similarity = float(np.clip(transformed[0, 1] / response.prod(), -1., 1.))
    report.update(slider_labels=["Source shift", "Source gap"] if editable else ["Source shift"],
                  slider_rms_per_ev=response.tolist() if editable else [float(response[0])],
                  slider_cosine=similarity, source_shift_ev=float(theta[SHIFT]),
                  passed=bool(report["passed"] and not report["guarded"] and np.isfinite(response).all()))
    return report


def curves(options, theta):
    return checks.curves((), physical(options, theta))
