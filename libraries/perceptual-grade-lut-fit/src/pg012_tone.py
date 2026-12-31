"""Apply the same neutral Tone function through two different signed color charts."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, b02_tone, chart, control_toning, ok_jmh, ok_model, pg01_spec, pg012_spec
from . import pg012_chart as model, stages, tone


CHARTS = ("jmh", "cam")
HK_VARIANT = "jmh_hk55"
HK_COEFFICIENT = 55.
# Positive input EV moves the source to the right, darkening the corresponding range.
EDITS = {
    "toe_lift_ev": (1., 2.5, "Lift the toe", "Deepen the toe"),
    "input_midtones_ev": (.5, 1.25, "Darken midtones", "Lift midtones"),
    "input_highlights_ev": (.75, 1.75, "Lower highlights", "Lift highlights"),
    "midtone_contrast": (.5, 1.25, "Increase midtone contrast", "Reduce midtone contrast"),
    "white_contrast": (.5, 1.25, "Increase contrast at white", "Reduce contrast at white"),
}


def designs(record):
    if (record["format"] != "pg012-modcam16-v1" or record["space"] != "cam"
            or record["decision"]["reasons"]):
        raise ValueError("Expected the accepted rounded modCAM16 study layout")
    return {"jmh": model.design("jmh"), "cam": model.design("cam", record["positions"])}


def edits():
    for key, (small, large, plus, minus) in EDITS.items():
        for sign, action in ((1, plus), (-1, minus)):
            yield dict(key=key, direction="increase" if sign > 0 else "decrease",
                       amounts=[sign * small, sign * large], instruction=action)


def prepare(design, settings):
    theta = model.parameters(design, settings)
    return model.curve(design, theta, jnp.array([0., *design.layout[:2], 100., design.layout[2]]))


def neutral(height, source, target):
    """Exact neutral-equivalent transfer, including the open cone-response tails."""
    if source == target:
        return height
    if source == "jmh":
        gray = ok_jmh.nits(height) / pg012_spec.REFERENCE
        return chart.enter(jnp.broadcast_to(gray[..., None], (*gray.shape, 3)))[..., 0]
    r = chart.neutral_response(height) / 400.
    t = jnp.where(r <= .5, r / jnp.maximum(1. - r, .5), 4. * r - 1.)
    return ok_jmh.neutral(pg01_spec.REFERENCE * (27.13 * t)**(1. / .42) / chart.FL)


def remap(height, curve, donor, receiver, *, inverse=False):
    """Evaluate a fixed neutral curve in the receiving chart's brightness units."""
    value = b02_tone.remap(neutral(height, receiver, donor), curve, model.PG.family, inverse=inverse)
    return neutral(value, donor, receiver)


def compensated(points, curve, donor, *, inverse=False):
    """Change sqrt(J² + 55 M) along a fixed signed JMh ray."""
    j = points[..., 0]
    term = HK_COEFFICIENT * stages._chroma(points[..., 1:])
    height = jnp.sqrt(j * j + term)
    mapped = remap(height, curve, donor, "jmh", inverse=inverse)
    # Scaling J and M together gives J² s² + 55 M s = mapped².
    gain = tone.ray_gain(j, term, stages._denominator(mapped), height == 0.)
    return points * gain[..., None]


def move(points, curve, donor, receiver):
    """Conjugate the donor spline by the neutral transfer. Keep the receiver's ray law."""
    if receiver == donor:
        if receiver == "jmh":
            return ok_model._native_tone(points, curve, False)
        return b02_tone.apply(None, points, curve, model.PG.family)
    h = jnp.abs(points[..., 0]) if receiver == "jmh" else control_toning.brightness(points)
    mapped = remap(h, curve, donor, receiver)
    if receiver == "jmh":
        # At signed J=0 a color can still have M. Use the limiting neutral gain.
        slope = curve[3][0]**(pg012_spec.GAMMA / pg01_spec.GAMMA)
        gain = jnp.where(h > 0., mapped / stages._denominator(h), slope)
    else:
        gain = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(points[..., 1:]), mapped, h == 0.)
    return points * gain[..., None]


@partial(jax.jit, static_argnames=("donor", "receiver"))
def render(pixels, curve, donor, receiver):
    if donor not in CHARTS or receiver not in (*CHARTS, HK_VARIANT):
        raise ValueError("Unknown Tone chart")
    if receiver == HK_VARIANT:
        return ok_jmh.leave(compensated(ok_jmh.enter(pixels), curve, donor))
    if receiver == "jmh":
        return ok_jmh.leave(move(ok_jmh.enter(pixels), curve, donor, receiver))
    return ap1_guard.decode(chart.close(move(chart.enter(pixels), curve, donor, receiver)))


def audit(models, *, hk=False):
    """Compare actual decoded AP1 neutrals from both sides of a review."""
    ramp = np.r_[0., np.geomspace(1.e-8, 1.e5, 2049), *pg012_spec.TONE_NITS, 203.]
    rgb = np.repeat((ramp / 203.)[:, None], 3, axis=1)
    rows = []
    for donor, d in models.items():
        for edit in edits():
            for amount in edit["amounts"]:
                curve = prepare(d, {edit["key"]: amount})
                left, right = ("jmh", HK_VARIANT) if hk else (donor, "cam" if donor == "jmh" else "jmh")
                baseline = np.asarray(render(rgb, curve, donor, left))
                other = np.asarray(render(rgb, curve, donor, right))
                residual = np.max(np.abs(baseline - other) / (1. + np.abs(baseline)))
                if not residual < 1.e-10:
                    raise ValueError("Unmatched decoded neutral curve")
                rows.append(dict(donor=donor, key=edit["key"], amount=amount, maximum=float(residual)))
    return dict(samples=len(rgb), curves=rows, maximum=max(r["maximum"] for r in rows))
