"""Isolated global chroma gain and pre-Black HK brightness for open Grade fits."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b02_model, b02_tone, b15_model, b25_effective_model as a02
from . import b25_model, b26_model, control_appearance as app, control_toning, f9_model, stages


_LEVELS = (20, 50, 100)
_Q = np.arange(1000) / 1000.
_HK = np.linspace(0., 200., 801)


@partial(jax.jit, static_argnums=(0,))
def _sample(d, theta, q, hk):
    knots = alt_order_knots.knots(d.locations)
    controls = f9_model.settings(theta, knots, d)
    neutral = jnp.stack((hk, jnp.zeros_like(hk), jnp.zeros_like(hk)), axis=-1)
    ja = jnp.repeat(jnp.array(_LEVELS), len(q))
    c = ja * jnp.tile(stages._decode_saturation(q), len(_LEVELS))
    rays = jnp.stack((ja, c, jnp.zeros_like(c)), axis=-1)

    if d == a02.DESIGN:
        toned = f9_model.advance("T", controls, neutral, knots, d)
        output = a02.global_stages(theta, rays)[-1]
    else:
        if isinstance(d, b26_model.Design):
            prepared = b26_model.prepare(theta, knots[0], d)
            output = b26_model.saturation(controls, rays, knots, d)
        elif type(d) is b25_model.Design:
            prepared = b15_model.prepare(theta, knots[0], d.variant, d.shadow_j)
            output = b02_model.advance("S", controls, rays, knots, d)
        else:
            raise ValueError("Unsupported open Grade for B26 curves")
        toned = b02_tone.apply(controls, neutral, prepared, d.family)
    # All three global laws start with Contrast then Gain. Every shoulder
    # has unit tangent at its knee, including when the knee is zero.
    near_neutral = jnp.exp2(theta[app.PIVOT]) / theta[app.CONTRAST]
    gain = jnp.where(c > 0., stages._chroma(output[:, 1:]) / stages._denominator(c), near_neutral)
    return gain.reshape(len(_LEVELS), -1), control_toning.brightness(toned)


def curves(d, theta):
    """Sample decoded settings on identical positive J_A rays and neutral Tone inputs."""
    gain, tone = map(np.asarray, _sample(d, theta, _Q, _HK))
    if not np.isfinite(gain).all() or not np.isfinite(tone).all():
        raise ValueError("Nonfinite B26 response")
    return dict(q=_Q.tolist(), tone_x=_HK.tolist(), tone_y=tone.tolist(),
                **{f"gain{j}": row.tolist() for j, row in zip(_LEVELS, gain, strict=True)})
