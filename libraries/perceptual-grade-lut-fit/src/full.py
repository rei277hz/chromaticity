"""Full Grade fit with soft native AP1 gamut mapping."""
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, chart, joint, stages, tone, warp


WARP = slice(len(joint.NAMES), len(joint.NAMES) + len(warp.NAMES))
EFFECTS = slice(WARP.stop, WARP.stop + len(stages.NAMES))
NAMES = (*joint.NAMES, *warp.NAMES, *stages.NAMES)
DEFAULTS = np.concatenate((joint.DEFAULTS, warp.DEFAULTS, stages.DEFAULTS))
BLACK_INDEX = joint.BLACK_INDEX
FIXED_SETTINGS = {**joint.FIXED_SETTINGS, **stages.FIXED_SETTINGS}


def warp_from_unit(z):
    return warp.LOWER + z[WARP] * (warp.UPPER - warp.LOWER)


def warp_certified_unit(z):
    """Cheap host admission check before a full-lattice solver evaluation."""
    return warp.certified(warp_from_unit(np.asarray(z, dtype=np.float64)))


def from_unit(z):
    z = jnp.asarray(z, dtype=jnp.float64)
    return jnp.concatenate((joint.from_unit(z[:WARP.start]), warp_from_unit(z), stages.from_unit(z[EFFECTS])))


def to_unit(theta):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (len(NAMES),) or not np.isfinite(theta).all():
        raise ValueError(f"Expected {len(NAMES)} finite native Grade controls")
    if not warp.certified(theta[WARP]):
        raise ValueError("Warp settings failed the six-sector invertibility certificate")
    warp_z = (theta[WARP] - warp.LOWER) / (warp.UPPER - warp.LOWER)
    return np.concatenate((joint.to_unit(theta[:WARP.start]), warp_z, stages.to_unit(theta[EFFECTS])))


def physical_chart(graded_ap1, theta, black_j=None):
    opened = warp.apply(chart.enter(graded_ap1), theta[WARP])
    toned = tone.apply(opened, theta[9:WARP.start], black_j=black_j)
    shaped = stages.apply(toned, theta[EFFECTS])
    return chart.close(shaped)


def guarded_ap1(graded_ap1, theta, black_j=None, *, saturation_curve="rational",
                limit_to_gamut=True):
    physical = physical_chart(graded_ap1, theta, black_j)
    output = stages.output(physical, theta[EFFECTS], saturation_curve=saturation_curve,
                           limit_to_gamut=limit_to_gamut)
    return ap1_guard.decode(output)


def reference_physical_chart(graded_ap1, theta):
    opened = warp.reference_apply(chart.reference_enter(graded_ap1), theta[WARP])
    toned = tone.reference_apply(opened, theta[9:WARP.start])
    shaped = stages.reference_apply(toned, theta[EFFECTS])
    return chart.reference_close(shaped)


def reference_guarded_ap1(graded_ap1, theta, *, saturation_curve="rational",
                          limit_to_gamut=True):
    physical = reference_physical_chart(graded_ap1, theta)
    output = stages.reference_output(physical, theta[EFFECTS], saturation_curve=saturation_curve,
                                    limit_to_gamut=limit_to_gamut)
    return ap1_guard.reference_decode(output)
