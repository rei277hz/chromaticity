"""Small AP1 Output layouts using the ACES reference gamut compression parameterization."""
import jax.numpy as jnp
import numpy as np

from . import alt_output as prior, alt_output_checks as checks, ap1_guard, chart


# ACES 1.3 Reference Gamut Compression, RRT-independent Look Modification
# Transform (LMT.Academy.ReferenceGamutCompress), in C/M/Y deficit order.
# Here compression runs directly in AP1 and saturates at the zero-channel
# boundary. The ACES transform itself permits negative channels beyond Limit.
THRESHOLDS = np.array([.815, .803, .880])
LIMITS = np.array([1.147, 1.264, 1.312])
POWER = 1.2
_WIDTH = 1. - THRESHOLDS
_REACH = LIMITS - 1.
# Scale 1 recovers the preset distances on each side of zero. Stop at the
# first original slider bound reached by the linked threshold and limit.
_MAXIMUM = 1. / np.maximum(_WIDTH, _REACH)
_T, _L, _P = prior._T, prior._L, prior._P
OPTIONS = {
    "hard-clip": ("output", "Hard clip", "Clip negative AP1 values at zero as a diagnostic.", -8),
    "rgc-preset": ("output", "Adapted ACES preset",
                   "ACES 1.3 reference thresholds, limits and power 1.2 in AP1, clamped at zero.", 0),
}
for _layout, _label, _description in (
        ("fixed", "Fixed C/M/Y", "Use fixed ACES 1.3 reference thresholds and limits."),
        ("master", "One scale", "Scale all three preset widths and reaches together."),
        ("pair", "Shared threshold and limit", "Fit one threshold and one limit across all three deficits."),
        ("cmy", "C/M/Y scales", "Scale the preset width and reach separately for each deficit.")):
    for _suffix, _power, _cost in (("half", .5, -3), ("one", 1., -5)):
        OPTIONS[f"rgc-{_layout}-{_suffix}"] = (
            "output", f"{_label} · p = {_power:g}", _description + f" Fix roll-off at {_power:g}.", _cost)
INITIAL = tuple((key,) for key in OPTIONS)
DIAGNOSTIC = ("hard-clip",)


def compatible(options):
    return not options or (len(options) == 1 and options[0] in OPTIONS)


def _layout(options):
    if not options:
        return "original", ()
    if options[0] == "hard-clip":
        return "clip", ()
    if options[0] == "rgc-preset":
        return "fixed", ()
    _, layout, power = options[0].split("-")
    return layout, ("power-" + power,)


def configure(options, names, reset, active):
    if not options:
        return
    layout, power = _layout(options)
    enabled = bool(active[_P])
    active[prior._OUTPUT] = False
    reset[_P] = prior._FIXED[power[0]] if power else POWER
    if layout == "fixed":
        reset[_T], reset[_L] = THRESHOLDS, LIMITS
    elif layout == "master":
        names[_L.start] = "output_compression_scale"
        reset[_L.start] = 0.
        active[_L.start] = enabled
    elif layout == "cmy":
        names[_L] = ["output_" + name + "_scale" for name in ("cyan", "magenta", "yellow")]
        reset[_L] = 0.
        active[_L] = enabled
    elif layout == "pair":
        names[_T.start], names[_L.start] = "output_shared_threshold", "output_shared_limit"
        active[[_T.start, _L.start]] = enabled


def start(options, z, origin):
    layout, _ = _layout(options)
    if layout == "master":
        # Project the original unit Limit draws onto the common reach direction.
        ratios = _REACH * _MAXIMUM.min()
        z[_L.start] = np.clip(np.dot(z[_L], ratios) / np.dot(ratios, ratios), 0., 1.)
    elif layout == "cmy":
        z[_L] = np.minimum(z[_L] / (_MAXIMUM * _REACH), 1.)
    elif layout == "pair":
        z[_T.start] = z[_T].mean()
        z[_L.start] = z[_L].mean()


def decode(options, z, theta):
    layout, _ = _layout(options)
    if layout == "master":
        return theta.at[_L.start].set(z[_L.start] * _MAXIMUM.min())
    if layout == "cmy":
        return theta.at[_L].set(z[_L] * _MAXIMUM)
    return theta


def _expanded(options, theta):
    """Materialize linked controls for the original shoulder and its diagnostics."""
    layout, power = _layout(options)
    v = jnp.asarray(theta)
    if layout == "original":
        return power, v
    if layout == "clip":
        return power, v.at[_L].set(1.)
    v = v.at[_P].set(prior._FIXED[power[0]] if power else POWER)
    if layout == "fixed":
        return power, v.at[_T].set(THRESHOLDS).at[_L].set(LIMITS)
    if layout == "pair":
        return power, v.at[_T].set(v[_T.start]).at[_L].set(v[_L.start])
    scale = v[_L.start] if layout == "master" else v[_L]
    return power, v.at[_T].set(1. - scale * _WIDTH).at[_L].set(1. + scale * _REACH)


def parameters(options, theta):
    return prior.parameters(*_expanded(options, theta))


def compress(options, theta, rgb):
    if "hard-clip" in options:
        return jnp.maximum(rgb, 0.)
    return prior.compress(*_expanded(options, theta), rgb)


def apply(options, theta, points):
    return compress(options, theta, ap1_guard.decode(chart.close(points)))


def screen(options, theta, points):
    return checks.screen(*_expanded(options, theta), points)


def curves(options, theta):
    return checks.curves(*_expanded(options, theta))
