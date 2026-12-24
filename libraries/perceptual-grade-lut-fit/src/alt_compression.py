"""Compression laws on the signed 65 J_A slope axis for the extended Appearance study."""
import jax
import jax.numpy as jnp

from . import control_appearance as prior, stages


OPTIONS = {
    "comp-algebraic": ("shoulder", "Algebraic shoulder",
                       "Map excess x to x/√(1 + (qx/100)²). Fit squared Strength.", 1),
    "comp-scaled": ("shoulder", "Lightness-scaled shoulder",
                    "Use 50 + j₀/2 instead of 100 in the rational shoulder, with j₀ at the knee intersection.", 1),
    "comp-soft": ("shoulder", "Half-power shoulder",
                  "Map excess x to x/(1 + √(qx/100))². Fit square-root Strength.", 2),
    "comp-round": ("shoulder", "Three-halves shoulder",
                   "Map excess x to x/(1 + (qx/100)¹·⁵)^(2/3). Fit Strength to the power 1.5.", 4),
    "comp-root": ("shoulder", "Root tail",
                  "Map x to 2x/(1 + √(1 + 4qx/100)), with an unbounded square-root tail.", 1),
    "comp-log": ("shoulder", "Log tail", "Map x to log(1 + kx)/k with k = q/100.", 2),
    "comp-asinh": ("shoulder", "Asinh tail",
                   "Map x to asinh(kx)/k with k = q/100. Fit squared Strength.", 3),
    "comp-retain": ("shoulder", "Ten percent tail",
                    "Keep 10% of the excess uncompressed and apply the rational shoulder to the other 90%.", 1),
    "comp-knee-zero": ("shoulder", "Zero Knee", "Compress from the neutral axis with adjustable Slope.", -3),
    "comp-knee-low": ("shoulder", "Low Knee", "Fix the compressed Saturation Knee at 0.25.", -1),
    "comp-knee-default": ("shoulder", "Default Knee", "Fix the compressed Saturation Knee at 0.65.", -1),
    "comp-slope-zero": ("shoulder", "Zero Slope", "Compress at constant J_A with adjustable Knee.", -5),
    "comp-strength-only": ("shoulder", "Strength only", "Compress at constant J_A from the neutral axis.", -7),
    "comp-off": ("shoulder", "No compression", "Remove the entire compression stage.", -8),
}
INITIAL = tuple((k,) for k in OPTIONS)
DIAGNOSTIC = ()
Q, K, S = prior.STRENGTH, prior.KNEE, prior.SLOPE
_SHADOW = 65.
_KNEES = {"comp-knee-zero": 0., "comp-knee-low": .25, "comp-knee-default": .65, "comp-strength-only": 0.}
_ZERO_SLOPE = ("comp-slope-zero", "comp-strength-only")
# The leading departure from identity is proportional to q^p. Optimizing
# this coordinate gives a finite, nonzero sensitivity at q=0.
_POWER = {"comp-soft": .5, "comp-round": 1.5, "comp-asinh": 2., "comp-algebraic": 2.}
_NAMES = {.5: "sqrt_chroma_compression_strength", 1.5: "chroma_compression_strength_power_1_5",
          2.: "chroma_compression_strength_squared"}


def compatible(options):
    return sum(key in OPTIONS for key in options) <= 1


def configure(options, names, reset, active):
    for key in options:
        if key in _POWER:
            names[Q] = _NAMES[_POWER[key]]
        if key in _KNEES:
            reset[K], active[K] = _KNEES[key], False
        if key in _ZERO_SLOPE:
            reset[S], active[S] = 0., False
        if key == "comp-off":
            active[Q:S + 1] = False


def start(options, z, origin):
    for key in options:
        if key in _POWER:
            z[Q] **= _POWER[key]
        if key in _KNEES:
            # Keep the physical Slope of the draw when freeing its coupled
            # limit. All fixed knees decode below 0.9, so the full range fits.
            bound = stages.chroma_slope.slope_limit(.95 * z[K])
            z[S] = .5 + (z[S] - .5) * bound
            z[K] = _KNEES[key] / .95
        if key in _ZERO_SLOPE:
            z[S] = .5


def decode(options, z, theta):
    for key in options:
        if key in _POWER:
            theta = theta.at[Q].set(8.**_POWER[key] * z[Q])
        if key in _KNEES and key not in _ZERO_SLOPE:
            theta = theta.at[S].set(2. * z[S] - 1.)
    return theta


def _gain(key, x, strength, inverse):
    """Ratio of mapped excess to x, continued to one at the origin."""
    z = x / 100.
    if key in ("comp-soft", "comp-round"):
        u = strength * jnp.where(z > 0., jnp.sqrt(stages._denominator(z)), 0.)
        if key == "comp-round":
            u *= z
        d = jnp.where(u < 1., 1. - u, jnp.nan) if inverse else 1. + u
        return 1. / (d * d) if key == "comp-soft" else d**(-2. / 3.)
    if key == "comp-asinh":
        # Avoid the square root's singular gradient with respect to q² at reset.
        u = strength * z**2
        t = jnp.sqrt(jnp.where(u < 1.e-6, 1., u))
        if inverse:
            return jnp.where(u < 1.e-6, 1. + u * (1. / 6. + u / 120.), jnp.sinh(t) / t)
        return jnp.where(u < 1.e-6, 1. + u * (-1. / 6. + 3. * u / 40.), jnp.arcsinh(t) / t)
    u = strength * z
    if key == "comp-root":
        return 1. + u if inverse else 2. / (1. + jnp.sqrt(1. + 4. * u))
    if key == "comp-log":
        if inverse:
            return jnp.where(u == 0., 1. + .5 * u, jnp.expm1(u) / stages._denominator(u))
        return jnp.where(u == 0., 1. - .5 * u, jnp.log1p(u) / stages._denominator(u))
    if key == "comp-retain":
        if not inverse:
            return (1. + .1 * u) / (1. + u)
        # Solve .1u r² + (1−u)r − 1 = 0 for the positive inverse ratio.
        root = jnp.sqrt((1. - u)**2 + .4 * u)
        return jnp.where(u <= 1., 2. / (root + 1. - u), (root + u - 1.) / (.2 * stages._denominator(u)))
    raise ValueError(f"Unknown compression curve {key}")


def apply(options, theta, points, *, inverse=False, shadow=_SHADOW):
    key = next((k for k in options if k in OPTIONS), None)
    if key == "comp-off":
        return points
    ja, ab = points[..., 0], points[..., 1:]
    controls = theta[Q:S + 1]
    if key not in ("comp-soft", "comp-round", "comp-log", "comp-root", "comp-asinh", "comp-retain"):
        law = {"comp-algebraic": "algebraic", "comp-scaled": "scaled"}.get(key, "rational")
        return stages._shoulder(ja, ab, controls, shadow=shadow, compression=law, inverse=inverse)

    strength, position, slope = controls
    knee = stages._decode_saturation(position)
    height, c = jnp.abs(ja), stages._chroma(ab)
    active = c > knee * height
    interior = active & (height > 0.)
    level = jnp.where(interior, height, shadow)
    axis = stages._slope_axis(level, shadow, 1.)
    # The knee is the same in both directions because F(j) − slope*C
    # stays fixed. Zero lightness has its own unmoving signed branch.
    join = stages._slope_root(axis - slope * c, shadow, 1., slope * knee)
    start = knee * jnp.where(interior, join, height)
    x = jnp.where(active, c - start, 0.)
    ratio = _gain(key, x, strength, inverse)
    shift = slope * x * (ratio - 1.)
    mapped = stages._slope_root(axis + shift, shadow, 1.)
    mapped += jax.lax.stop_gradient(jnp.where(shift == 0., level - mapped, 0.))
    j = jnp.where(interior, jnp.sign(ja) * mapped, ja)
    gain = ratio + (1. - ratio) * start / stages._denominator(c)
    return jnp.concatenate((j[..., None], ab * gain[..., None]), axis=-1)
