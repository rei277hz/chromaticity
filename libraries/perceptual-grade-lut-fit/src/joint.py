"""Grade Linear and Tone with H–K repair and the native AP1 guard."""
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, chart, linear, tone

NAMES = (*linear.NAMES, *tone.NAMES)
DEFAULTS = np.concatenate((linear.DEFAULTS, tone.DEFAULTS))
BLACK_INDEX = len(linear.NAMES) + tone.BLACK_INDEX
FIXED_SETTINGS = tone.FIXED_SETTINGS


def from_unit(z):
    return jnp.concatenate((linear.from_unit(z[:9]), tone.from_unit(z[9:])))


def to_unit(theta):
    return np.concatenate((linear.to_unit(theta[:9]), tone.to_unit(theta[9:])))


def guarded_ap1(graded_ap1, tone_settings, black_j=None):
    opened = chart.enter(graded_ap1)
    toned = tone.apply(opened, tone_settings, black_j=black_j)
    return ap1_guard.apply(chart.hk_guard(chart.close(toned)))


def reference_guarded_ap1(graded_ap1, tone_settings):
    opened = chart.reference_enter(graded_ap1)
    toned = tone.reference_apply(opened, tone_settings)
    return ap1_guard.reference_apply(chart.reference_hk_guard(chart.reference_close(toned)))
