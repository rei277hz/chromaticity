"""Stage coverage and physical-control response for the signed JMh shadow study."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import control_curvature, f9_model, jmh_shadow as sh, linear


_TONE = (sh.LOW, sh.DEPTH, "shadow_contrast")
_LIGHT = (*_TONE, "input_midtones_ev", "midtone_contrast", "merged_black_level")
_TINT = (*sh.SHADOWS, *sh.LOW_TINT, "toning_midtones_a", "toning_midtones_b")
_Y = linear.AP1_TO_XYZ_D65[1]
_SAMPLES = 1024
_BLOCK = 8192
_EV = np.linspace(-20., 3., 185)
_RAYS = np.array([[1., 1., 1.], [.15, .3, 1.], [-.24, -.1, 1.]])
_RAMPS = (_RAYS[:, None] * np.exp2(_EV)[None, :, None]).reshape(-1, 3)


def _supported(data):
    scene, weight = map(np.asarray, data)
    if (weight.ndim != 1 or scene.shape != (len(weight), 3) or not np.isfinite(weight).all()
            or np.any(weight < 0.) or not np.any(weight > 0.)):
        raise ValueError("Invalid shadow sample weights")
    keep = weight > 0.
    if not np.isfinite(scene[keep]).all():
        raise ValueError("Nonfinite supported AP1 colors")
    return scene[keep], weight[keep] / weight[keep].sum(dtype=float)


def _blocks(fn, scene):
    """Keep the same compiled shape across both charts and all grade masks."""
    for i in range(0, len(scene), _BLOCK):
        block = scene[i:i + _BLOCK]
        padded = np.pad(block, ((0, _BLOCK - len(block)), (0, 0)), mode="edge")
        yield np.asarray(fn(padded))[:len(block)]


@partial(jax.jit, static_argnames=("d",))
def _lights(d, theta, scene):
    trace = sh.trace(d, theta, scene)
    return jnp.stack((trace["input"][:, 0], trace["black"][:, 0]), axis=-1)


def _coverage(scene, mass, lights, tone, tint):
    if not np.isfinite(lights).all():
        raise ValueError("Nonfinite shadow stage lightness")
    signs = dict(negative_ap1=np.any(scene < 0., axis=1), negative_linear_j=lights[:, 0] < 0.,
                 negative_toning_j=lights[:, 1] < 0.)

    def fractions(use):
        return {key: float(mass[use & sign].sum()) for key, sign in signs.items()}

    def partition(values, levels):
        # Exact knots belong to the interval on their left, including the first fade.
        index = np.searchsorted(levels[1:], np.abs(values), side="left")
        rows = []
        for i, low in enumerate(levels):
            use = index == i
            high = float(levels[i + 1]) if i < len(levels) - 1 else None
            rows.append(dict(low=float(low), high=high, weight=float(mass[use].sum()), **fractions(use)))
        return rows

    spans = dict(tone=partition(lights[:, 0], tone), toning=partition(lights[:, 1], tint))
    return dict(**fractions(np.ones(len(scene), bool)), intervals=spans, samples=len(mass),
                tone_low=spans["tone"][0]["weight"], toning_low=spans["toning"][0]["weight"])


def _tints(d):
    return np.array([0., *d.layout[4 if d.tint == "merged" else 3:6], 100., d.layout[6]])


def coverage(d, fits, samples):
    """All sign and interval masses are unconditional fractions of one grade's photo weight."""
    result = {}
    for row in fits:
        name = row["grade"]
        scene, mass = _supported(samples[name])
        theta = sh.parameters(d, row["controls"])
        lights = np.concatenate(list(_blocks(partial(_lights, d, theta), scene)))
        tone = np.asarray(sh.curve(d, jnp.asarray(theta))[0])
        result[name] = _coverage(scene, mass, lights, tone, _tints(d))
    return result


def _geometry(curve):
    """Estimate geometric curvature on each rational segment and both sides of its joins."""
    source, target, rates, slopes = map(np.asarray, curve)
    if not (np.all(np.diff(source) > 0.) and np.all(np.diff(target) > 0.) and np.all(slopes > 0.)):
        raise ValueError("Nonmonotone shadow spline")
    # Rational quadratic derivative, expressed with positive terms as in the inverse.
    near = np.geomspace(1.e-9, .004, 12)
    t = np.unique(np.r_[0., near, np.linspace(0., 1., 257), 1. - near, 1.])
    a, b = slopes[:-1, None], slopes[1:, None]
    r = rates[:, None]
    width = np.diff(source)[:, None]
    u = 1. - t
    cross = t * u
    delta = a + b - 2. * r
    denominator = r + delta * cross
    numerator = a * u**2 + 2. * r * cross + b * t**2
    slope = (r / denominator)**2 * numerator
    derivative = 2. * ((r - a) * u + (b - r) * t)
    change = (r / denominator)**2 * (derivative - 2. * numerator * delta * (u - t) / denominator) / width
    bend = 100. * np.abs(change) / (1. + slope**2)**1.5
    x = source[:-1, None] + t * width
    x[:, -1] = source[1:]
    y = target[:-1, None] + np.diff(target)[:, None] * (r * t**2 + a * cross) / denominator
    if not np.isfinite([x, y, slope, bend]).all() or slope.min() <= 0.:
        raise ValueError("Invalid shadow curvature")
    # Include every join and both one-sided curvature limits in the smaller plot.
    pick = np.unique(np.r_[0, 1, np.arange(12, len(t) - 12, 4), len(t) - 2, len(t) - 1, bend.argmax(axis=1)])
    stats = dict(source=source.tolist(), target=target.tolist(), peak_curvature=float(bend.max()),
                 peak_input_j=float(x.ravel()[bend.argmax()]), minimum_slope=float(slope.min()),
                 maximum_slope=float(slope.max()), low_peak_curvature=float(bend[:-2].max()))
    return stats, tuple(v[:, pick].ravel() for v in (x, y, slope, bend))


def _tint_curve(d):
    """Coefficient of the lowest active Toning pair at the actual signed input J."""
    anchors = _tints(d)
    v = np.unique(np.r_[np.linspace(0., 100., 101), np.geomspace(1.e-3, 100., 101),
                        (anchors[1:3, None] * [1. - 1.e-6, 1., 1. + 1.e-6]).ravel(),
                        anchors[3] if d.tint == "disabled" else 100.])
    signed = np.r_[-v[:0:-1], v]
    j = np.abs(signed)
    if d.tint == "disabled":
        lo, mid, hi = anchors[1:4]
        rise = np.clip((j - lo) / (mid - lo), 0., 1.)
    else:
        mid, hi = anchors[1:3]
        t = np.minimum(j / mid, 1.)
        rise = t**2 * (3. - 2. * t)
    return signed, rise - np.clip((j - mid) / (hi - mid), 0., 1.)


@partial(jax.jit, static_argnames=("d",))
def _grade(d, theta, scene, layout):
    return sh.grade(theta, scene, design=d, layout=layout)


def _curves(d, theta):
    geometry, (light, output, slope, bend) = _geometry(sh.curve(d, jnp.asarray(theta)))
    curves = {}

    def add(key, title, x, y, x_label, y_label):
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite {title}")
        curves[key] = dict(title=title, x=x.tolist(), y=y.tolist(), x_label=x_label, y_label=y_label)

    add("tone", "Tone", light, output, "Input J", "Output J")
    level = theta[sh.INDEX["merged_black_level"]] * f9_model.lift_scale(d.base)
    lifted = f9_model.black_j(d.base, output, level, d.layout[7], d.base.locations[9])
    add("black", "Tone through Black", light, lifted, "Input J", "Pre-Toning J")
    add("slope", "Tone slope", light, slope, "Input J", "dJ out / dJ in")
    add("curvature", "Tone curvature", light, bend, "Input J", "Absolute curvature (White = 1)")
    add("tint", "Lowest active Toning pair", *_tint_curve(d), "Pre-Toning J", "Influence")
    scene = np.asarray(_grade(d, theta, _RAMPS, np.asarray(d.layout)))
    values = (scene @ _Y).reshape(len(_RAYS), -1)
    for i, key in enumerate(("neutral", "chromatic", "signed")):
        add(key, f"Open Grade · {key}", _EV, values[i], "Peak AP1 channel (EV)", "Output Y (White = 1)")
    return geometry, curves


def _summarize(names, changes, mass, shadows):
    """Measure squared energy outside the span of the other local edits."""
    weighted = (changes * np.sqrt(mass)[None, :, None]).reshape(len(names), -1)
    if not np.isfinite(weighted).all():
        raise ValueError("Nonfinite shadow derivatives")
    length = np.linalg.norm(weighted, axis=1)
    normalized = weighted / np.where(length > 0., length, 1.)[:, None]
    cosine = normalized @ normalized.T
    np.fill_diagonal(cosine, 0.)
    room = mass[shadows].sum()
    result = {}
    for i, name in enumerate(names):
        j = int(np.argmax(np.abs(cosine[i])))
        others = np.delete(normalized, i, axis=0).T
        response = normalized[i]
        residual = response - others @ np.linalg.lstsq(others, response, rcond=1.e-9)[0]
        magnitude = np.linalg.norm(changes[i], axis=1)
        order = np.argsort(magnitude)
        cumulative = np.cumsum(mass[order])
        peak = magnitude[order[np.searchsorted(cumulative, .99 * cumulative[-1])]]
        reach = mass[shadows & (magnitude >= .1 * peak)].sum() / room if room and peak > 1.e-12 else 0.
        result[name] = dict(rms=float(length[i] / np.sqrt(3.)), unique=float(np.clip(residual @ residual, 0., 1.)),
                            reach=float(reach), neighbor=names[j] if cosine[i, j] else None,
                            cosine=float(cosine[i, j]) if cosine[i, j] else None)
    return result


@partial(jax.jit, static_argnames=("d",))
def _render_changes(d, settings, scene):
    def render(theta):
        trace = {}
        output = sh.grade(theta, scene, design=d, trace=trace)
        return trace["tone"], trace["black"], trace["toning"], output

    return jax.vmap(render)(settings)


def _perturb(d, controls, names):
    """Central differences in physical units. Keep the other inputs fixed at ordered joins."""
    settings, differences = [], []
    center = sh.parameters(d, controls)
    for name in names:
        lo, hi = d.limits[name]
        value = controls.get(name, sh.DEFAULTS[name])
        delta = (hi - lo) * 1.e-5
        sides = []
        for x in (max(lo, value - delta), min(hi, value + delta)):
            try:
                theta = sh.parameters(d, controls | {name: x})
            except ValueError:
                if name not in ("input_low_midtones_ev", "input_midtones_ev"):
                    raise
                x, theta = value, center
            sides.append(x)
            settings.append(theta)
        if sides[0] >= sides[1]:
            raise ValueError(f"No independent probe for {name}")
        differences.append(sides[1] - sides[0])
    return np.asarray(settings), np.asarray(differences)


def _tint_support(d, names, light):
    """Each tint coefficient is zero at and beyond its two neighboring knots."""
    shadow, low, mid = d.layout[3:6]
    bounds = dict.fromkeys(sh.SHADOWS, (0., low))
    bounds.update(dict.fromkeys(sh.LOW_TINT, (0. if d.tint == "merged" else shadow, mid)))
    bounds.update(dict.fromkeys(_TINT[4:], (low, 100.)))
    j = np.abs(light)
    return np.array([(bounds[k][0] < j) & (j < bounds[k][1]) for k in names])


def _derivatives(d, controls, scene, mass):
    light = [name for name in _LIGHT if name in d.limits]
    tint = [name for name in _TINT if name in d.limits]
    names = light + tint
    settings, differences = _perturb(d, controls, names)
    values = _render_changes(d, settings, scene)
    # The tint perturbations share the same pre-Toning J. Outside each
    # coefficient's support the telescoping tint sum can leave roundoff,
    # which unit-normalizing the derivative would amplify into a response.
    support = _tint_support(d, tint, np.asarray(values[1][2 * len(light), :, 0]))
    y = scene @ _Y
    shadows = np.all(scene >= 0., axis=1) & (y >= 2.**-10) & (y <= 2.**-3)
    result = {}
    for stage, pixels in zip(("tone", "black", "toning", "grade"), values, strict=True):
        pixels = np.asarray(pixels)
        delta = (pixels[1::2] - pixels[::2]) / differences[:, None, None]
        count = len(light) - 1 if stage == "tone" else len(light)
        stats = _summarize(light[:count], delta[:count], mass, shadows)
        if stage in ("toning", "grade"):
            tint_delta = np.where(support[..., None], delta[len(light):], 0.)
            stats.update(_summarize(tint, tint_delta, mass, shadows))
        result[stage] = stats
    return result


def _compensation(d, rows, samples):
    """Keep all other edits fixed. Report the exact pair even when a slider cannot express it."""
    result = {key: {} for key in sh.SHADOW_EV}
    for row in rows:
        grade, controls = row["grade"], row["controls"]
        scene, mass = _supported(samples[grade])
        theta = sh.parameters(d, controls)

        def render(settings, layout):
            fn = lambda block: _grade(d, settings, block, np.asarray(layout))
            return np.concatenate(list(_blocks(fn, scene)))

        reference = render(theta, d.layout)

        def rms(settings, layout):
            residual = render(settings, layout) - reference
            return float(np.sqrt(np.average(np.mean(residual**2, axis=1), weights=mass)))

        for key in sh.SHADOW_EV:
            raised = sh.design(key)
            pair = np.asarray(sh.compensate(controls, d.layout, raised.layout))
            reachable = all(d.limits[k][0] <= v <= d.limits[k][1] for k, v in zip(sh.SHADOWS, pair, strict=True))
            error = None
            if reachable:
                edited = controls | dict(zip(sh.SHADOWS, pair, strict=True))
                error = rms(sh.parameters(d, edited), raised.layout)
            result[key][grade] = dict(fixed_rms=rms(theta, raised.layout), compensated_rms=error,
                                      reachable=reachable, pair=pair.tolist())
    return result


def measure(d, fits, samples):
    """Use each grade's supported holdout colors for its own decision metrics."""
    if not fits or len(samples) != len(fits) or {r["grade"] for r in fits} != samples.keys():
        raise ValueError("Expected matched shadow fits and photographic inputs")
    result = dict(looks={}, coverage=coverage(d, fits, samples), compensation={})
    if d.key == "current":
        result["compensation"] = _compensation(d, fits, samples)
    # Use one common source distribution for the two synthetic reference settings.
    references = [("reset", {}), ("mixed", sh.mixed(d))]
    for grade, controls in references + [(r["grade"], r["controls"]) for r in fits]:
        scene, mass = _supported(samples[grade if grade in samples else fits[0]["grade"]])
        idx, weights = control_curvature.sample(mass, _SAMPLES)
        derivatives = _derivatives(d, controls, scene[idx], weights)
        geometry, curves = _curves(d, sh.parameters(d, controls))
        result["looks"][grade] = dict(derivatives=derivatives, geometry=geometry, curves=curves,
                                      derivative_samples=len(idx))
    for family, members in (("tone", _TONE), ("tint", _TINT[:4])):
        for metric in ("unique", "reach"):
            scores = []
            for name in samples:
                stats = result["looks"][name]["derivatives"]["grade"]
                scores.append(min((stats[k][metric] for k in members if k in stats), default=0.))
            result[family + "_" + metric] = float(np.median(scores))
    return result
