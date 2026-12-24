"""One-slider Black Level alternatives with an explicit bound on the minimum slope."""
import jax.numpy as jnp
import numpy as np

from . import control_compact as compact, control_slope as slope, control_toning as toning


LEVEL = toning.BASE - 4
ENDPOINT = -2
FRACTION = -1
DEFAULT = compact.MID_GRAY
OPTIONS = {
    "black-endpoint-tone": ("endpoint", "Fade at Tone midtone", "Use the nominal −2.5 EV Tone destination.", 0),
    "black-endpoint-toning": ("endpoint", "Fade at Toning midtone", "Use the nominal −2 EV Toning anchor.", 0),
    "black-endpoint-shared": ("endpoint", "Shared fade endpoint", "Learn one endpoint in [35, 80] J_A.", 0),
    "black-endpoint-free": ("endpoint", "Independent fade endpoint", "Fit 35–80 J_A separately in each grade.", 0),
    "black-fraction-short": ("fraction", "Short linear section", "Start the quadratic join at M/4.", 0),
    "black-fraction-long": ("fraction", "Long linear section", "Start the quadratic join at 3M/4.", 0),
    "black-fraction-shared": ("fraction", "Shared linear section", "Learn one join at 25–75% of M.", 0),
    "black-fraction-free": ("fraction", "Independent linear section", "Fit the join at 25–75% of M per grade.", 0),
    "black-slope-025": ("slope", "Minimum slope 0.025", "Allow stronger lifts by lowering the slope floor.", 0),
    "black-slope-25": ("slope", "Minimum slope 0.25", "Restrict the lift by raising the slope floor.", 0),
    "black-positive-quadratic": ("positive", "Quadratic lift", "Positive displacement B (1 − t)² at t = J_A / M.", -2),
    "black-positive-rational": ("positive", "Rational lift", "Positive displacement B (1 − t)² / (1 − 2t/3).", 0),
    "black-positive-cubic": ("positive", "Cubic lift", "Positive displacement B (1 − t)² (1 + 2t/3).", -1),
    "black-negative-cubic": ("negative", "Cubic negative branch", "Join −M to black with one cubic Hermite arc.", -1),
    "black-negative-symmetric": ("negative", "Symmetric displacement", "Use B (1 − t²)² on both signs.", -5),
}
DIAGNOSTIC = ("black-endpoint-free", "black-fraction-free")


def compatible(options):
    # The even displacement also replaces the positive branch to keep a C1 join.
    linear = any(key.startswith("black-fraction-") for key in options)
    shape = any(key.startswith("black-positive-") for key in options)
    symmetric = "black-negative-symmetric" in options
    return not (linear and (shape or symmetric) or symmetric and shape)


def _endpoint(options):
    if "black-endpoint-tone" in options:
        return slope.TONE[-1]
    if "black-endpoint-toning" in options:
        return slope.TONING[-1]
    return DEFAULT


def _fraction(options):
    if "black-fraction-short" in options:
        return .25
    if "black-fraction-long" in options:
        return .75
    return .5


def _k(options, fraction):
    """Magnitude of the derivative of the displacement shape at black."""
    return 2. if "black-positive-quadratic" in options else 2. / (1. + fraction)


def minimum(options):
    return .025 if "black-slope-025" in options else .25 if "black-slope-25" in options else .1


def maximum(options, endpoint, fraction):
    """B ≤ M (1 − floor) / max(−f′). The negative branch contributes at most k."""
    peak = _k(options, fraction)
    if "black-negative-symmetric" in options:
        peak = 8. / (3. * np.sqrt(3.))
    elif "black-positive-cubic" in options:
        # The cubic has k=4/3 and steepest descent at t=1/6.
        peak = 25. / 18.
    return endpoint * ((1. - minimum(options)) / peak)


def configure(options, names, reset, active):
    if options:
        names[ENDPOINT], names[FRACTION] = "black_fade_endpoint", "black_linear_fraction"
        reset[ENDPOINT], reset[FRACTION] = _endpoint(options), _fraction(options)
        active[ENDPOINT] = "black-endpoint-free" in options
        active[FRACTION] = "black-fraction-free" in options


def start(options, z, origin, *, shared_endpoint=DEFAULT, shared_fraction=.5):
    if not options:
        return
    endpoint = shared_endpoint if "black-endpoint-shared" in options else _endpoint(options)
    fraction = shared_fraction if "black-fraction-shared" in options else _fraction(options)
    z[ENDPOINT], z[FRACTION] = (endpoint - 35.) / 45., (fraction - .25) * 2.
    z[LEVEL] = min(1., z[LEVEL] * compact.SCALES[2] / maximum(options, endpoint, fraction))


def decode(options, z, theta):
    if not options:
        return theta
    if "black-endpoint-free" in options:
        theta = theta.at[ENDPOINT].set(35. + 45. * z[ENDPOINT])
    elif "black-endpoint-shared" not in options:
        theta = theta.at[ENDPOINT].set(_endpoint(options))
    if "black-fraction-free" in options:
        theta = theta.at[FRACTION].set(.25 + .5 * z[FRACTION])
    elif "black-fraction-shared" not in options:
        theta = theta.at[FRACTION].set(_fraction(options))
    bound = maximum(options, theta[ENDPOINT], theta[FRACTION])
    return theta.at[LEVEL].set(z[LEVEL] * bound)


def curve(options, theta, ja):
    if not options:
        return compact.lift(jnp.stack((ja, ja, ja), axis=-1), 0., 0., theta[LEVEL], 0.)[..., 0]
    endpoint, q = theta[ENDPOINT], theta[FRACTION]
    t = jnp.clip(ja / endpoint, -1., 1.)
    if "black-negative-symmetric" in options:
        return ja + theta[LEVEL] * (1. - t**2)**2
    k = _k(options, q)
    if "black-positive-quadratic" in options:
        positive = (1. - t)**2
    elif "black-positive-rational" in options:
        positive = (1. - t)**2 / (1. + (k - 2.) * t)
    elif "black-positive-cubic" in options:
        positive = (1. - t)**2 * (1. + (2. - k) * t)
    else:
        positive = jnp.where(t < q, 1. - k * t, (1. - t)**2 / (1. - q**2))
    if "black-negative-cubic" in options:
        negative = (1. + t)**2 * (1. - (2. + k) * t)
    else:
        # Value and derivative agree at −1, −1/2 and 0 for every k.
        negative = jnp.where(t < -.5, (2. + .5 * k) * (1. + t)**2,
                             1. - k * t - (2. + 1.5 * k) * t**2)
    return ja + theta[LEVEL] * jnp.where(t >= 0., positive, negative)


def apply(options, theta, points):
    if not options:
        return compact.lift(points, 0., 0., theta[LEVEL], 0.)
    return jnp.concatenate((curve(options, theta, points[..., 0])[..., None], points[..., 1:]), axis=-1)
