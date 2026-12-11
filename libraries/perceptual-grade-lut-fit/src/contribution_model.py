"""Constrain the ordinary full-fit objective in native slider units."""
import jax
import jax.numpy as jnp
import numpy as np

from . import full, full_search, objective, tone
from .contribution_design import FAMILIES, GATE, NITS, STARTS, WARP_EV


def _indices(names):
    return np.array([full.NAMES.index(name) for name in names])


LANDMARKS = _indices(FAMILIES[NITS])
WARP_STOPS = _indices(FAMILIES[WARP_EV][:-1])
_TIED_WARP = np.arange(full.WARP.stop - full.WARP.start)
_TIED_WARP[WARP_STOPS - full.WARP.start] = WARP_STOPS[0] - full.WARP.start
GATE_INDEX = full.NAMES.index(FAMILIES[GATE][0])
REFERENCE = full.DEFAULTS.copy()
REFERENCE[full.NAMES.index("subtractive_density")] = 0.

# Separate shadow and midtone values at unit-box faces, even after exponentiation.
# White stays fixed in tone.input_nits. Its neighboring bounds are already in tone.
_SPACING = np.array([0., 1e-12, 0.])
_LOG_LOW = np.log(tone.LOWER[:tone.BLACK_INDEX]) - _SPACING
_LOG_HIGH = np.log(tone.UPPER[:tone.BLACK_INDEX]) - _SPACING
_LOG_SUM = np.sum(np.log(tone.DEFAULTS[:tone.BLACK_INDEX]) - _SPACING)
_SHADOW_LOW = max(_LOG_LOW[0], _LOG_SUM - _LOG_HIGH[1] - _LOG_HIGH[2])
_SHADOW_HIGH = min(_LOG_HIGH[0], _LOG_HIGH[1], _LOG_SUM - _LOG_LOW[1] - _LOG_LOW[2],
                   .5 * (_LOG_SUM - _LOG_LOW[2]))


def _midtone_interval(shadow, xp):
    """Leave enough of the fixed log sum for an in-range highlight."""
    remaining = _LOG_SUM - shadow
    low = xp.maximum(xp.maximum(_LOG_LOW[1], shadow), remaining - _LOG_HIGH[2])
    high = xp.minimum(_LOG_HIGH[1], remaining - _LOG_LOW[2])
    return low, xp.maximum(low, high)


def _shape_nits(unit):
    shadow = _SHADOW_LOW + unit[0] * (_SHADOW_HIGH - _SHADOW_LOW)
    low, high = _midtone_interval(shadow, jnp)
    midtone = low + unit[1] * (high - low)
    logs = jnp.stack((shadow, midtone, _LOG_SUM - shadow - midtone))
    return jnp.clip(jnp.exp(logs + _SPACING), tone.LOWER[:tone.BLACK_INDEX], tone.UPPER[:tone.BLACK_INDEX])


def _shape_unit(nits):
    logs = np.log(nits) - _SPACING
    logs += (_LOG_SUM - logs.sum()) / len(logs)
    shadow = np.clip(logs[0], _SHADOW_LOW, _SHADOW_HIGH)
    low, high = _midtone_interval(shadow, np)
    return ((shadow - _SHADOW_LOW) / (_SHADOW_HIGH - _SHADOW_LOW),
            (np.clip(logs[1], low, high) - low) / (high - low) if high > low else 0.)


def policy(config):
    names = {name for family in config.families for name in FAMILIES[family]}
    active = np.array([name in names for name in full.NAMES])
    fixed = REFERENCE.copy()
    if config.high_gate:
        fixed[GATE_INDEX] = 1.
    return active, fixed, config.tied_exposure, config.fixed_tone_scale


def warp_from_unit(z, active, fixed, tied, xp):
    native = full.warp_from_unit(z)
    native = xp.where(tied, native[_TIED_WARP], native)
    return xp.where(active[full.WARP], native, fixed[full.WARP])


def decode(z, active, fixed, tied, fixed_scale):
    theta = full.from_unit(z)
    # The other five unit coordinates carry zero derivative in the tied experiment.
    warp = warp_from_unit(z, active, fixed, tied, jnp)
    nits = jax.lax.cond(fixed_scale, lambda: _shape_nits(z[LANDMARKS[:-1]]), lambda: theta[LANDMARKS])
    return jnp.where(active, theta.at[LANDMARKS].set(nits), fixed).at[full.WARP].set(warp)


def loss(z, scene, targets, weights, active, fixed, tied, fixed_scale, native_warp=None):
    theta = decode(z, active, fixed, tied, fixed_scale)
    if native_warp is not None:
        # Evaluate the certified host values and keep derivatives through the unit map.
        traced_warp = theta[full.WARP]
        theta = theta.at[full.WARP].set(native_warp + (traced_warp - jax.lax.stop_gradient(traced_warp)))
    black_j = jnp.where(active[full.BLACK_INDEX], tone.black_from_unit(z[full.BLACK_INDEX]), 0.)
    return objective.loss(theta, scene, targets, weights, black_j=black_j)


value_gradient = jax.jit(jax.value_and_grad(loss))
native_settings = jax.jit(decode)


def projected_starts(config, sequence):
    """Use matched full-dimensional points, replacing duplicates after imposing constraints."""
    active, fixed, tied, fixed_scale = policy(config)
    reference_z = full.to_unit(fixed)

    def decode_warp(z):
        return warp_from_unit(z, active, fixed, tied, np)

    def project(index):
        point = np.where(active, sequence[index], reference_z)
        if tied:
            point[WARP_STOPS] = np.mean(point[WARP_STOPS])
        if fixed_scale:
            nits = np.asarray(full.from_unit(point))[LANDMARKS]
            point[LANDMARKS[:-1]] = _shape_unit(nits)
            point[LANDMARKS[-1]] = 0.
        return full_search.admit_start(point, reference_z, decode_warp)

    starts = {}
    for label, index in zip(STARTS, (0, 1, 2, 64), strict=True):
        # Reserve the other nominal IDs when reset and warm collapse on a mask.
        for source in (index, *range(3, 64), *range(65, len(sequence))):
            point = project(source)
            if all(not np.allclose(point, old, rtol=0, atol=1e-12) for _, old in starts.values()):
                starts[label] = (source, point)
                break
        else:
            raise ValueError(f"Could not construct four distinct starts for {config.key}")
    return starts
