"""Matched AP1 probes for the LUT-fit appearance-space comparison."""
from functools import lru_cache, partial
from time import perf_counter

import jax
import numpy as np

from . import ap1_guard, b16_capacity, chart, linear, ok_jmh, ok_model, ok_space
from . import pg01_fixtures, pg01_spec as spec


_INVERSE_LIMIT = 2.e-8
_GAMUT_LIMIT = 1.e-10
_BATCH = 4096
_REPEATS = 7
_Y = linear.AP1_TO_XYZ_D65[1]


def _signed_cube():
    # Cartesian product includes neutral black, near-black, sign changes and HDR.
    axis = [-16., -2., -1., -.18, -.02, -.001, -1.e-7, 0., 1.e-7, .001, .02, .18, 1., 2., 5., 16.]
    return np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)


def _wheel(angle, amount, nits):
    """AP1 hexagon with red at zero. Normalize luminance after mixing in white."""
    rgb = np.clip(np.abs((np.asarray(angle)[..., None] / 60. + [0., 4., 2.]) % 6. - 3.) - 1., 0., 1.)
    rgb = 1. - np.asarray(amount)[..., None] * (1. - rgb)
    return rgb * (np.asarray(nits) / spec.REFERENCE / (rgb @ _Y))[..., None]


def _uv(rgb):
    """D65-relative CIE 1976 coordinates, used only on the positive sweeps."""
    x, y, z = (rgb @ linear.AP1_TO_XYZ_D65.T).T
    return (4. * x + 9.j * y) / (x + 15. * y + 3. * z)


def _curves(d, forward, output):
    curves = {}
    white = _uv(np.ones(3))

    def plot(title, x, y, x_label, y_label):
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite {title} sweep")
        curves[title] = dict(x=x.tolist(), y=y.tolist(), x_label=x_label, y_label=y_label)

    def sweep(scene, controls, *, display=False):
        padded = np.pad(scene, ((0, _BATCH - len(scene)), (0, 0)))
        return np.asarray((output if display else forward)(ok_model.parameters(d, controls), padded))[:len(scene)]

    angle = np.linspace(0., 360., 145)
    wheel = _wheel(angle, .75, 36.)
    sat = sweep(wheel, dict(saturation_stops=.5))
    warp = sweep(wheel, {f"warp_radial_hue_offset_{hue}": 15. for hue in spec.HUES})
    exposure = sweep(wheel, {f"warp_exposure_stops_{hue}": 1. for hue in spec.HUES})
    for label, moved in (("Saturation +0.5 EV", sat), ("All Warp hue anchors +15°", warp),
                         ("All Warp Exposure sliders +1", exposure)):
        shift = np.angle((_uv(moved) - white) / (_uv(wheel) - white), deg=True)
        plot(label + " · hue shift", angle, shift, "AP1 wheel (°)", "Δ hue in u′v′ (°)")
        plot(label + " · luminance", angle, np.log2((moved @ _Y) / (wheel @ _Y)), "AP1 wheel (°)", "Δ Y (EV)")

    amount = np.linspace(0., 1., 129)
    for hue, label in ((240., "Blue"), (30., "Orange")):
        scene = _wheel(hue, amount, 36.)
        moved = sweep(scene, dict(saturation_contrast=1.5))
        plot(label + " · Saturation Contrast 1.5", amount, np.abs(_uv(moved) - white),
             "AP1 saturation", "Distance from D65 in u′v′")
    ev = np.linspace(-12., 5., 171)
    nits = spec.REFERENCE * np.exp2(ev)
    scene = _wheel(0., 0., nits)
    tone = sweep(scene, dict(shadow_contrast=.5, midtone_contrast=.5, white_contrast=-.5))
    plot("Neutral Tone · Shadow and Midtone +0.5, White −0.5", ev, np.log2((tone @ _Y) / (scene @ _Y)),
         "Input Y (EV from 203 nits)", "Δ Y (EV)")
    blue = _wheel(240., .98, nits)
    highlight = sweep(blue, dict(highlight_saturation=.5))
    plot("Blue · Highlight Saturation +0.5 EV", ev, np.abs(_uv(highlight) - white),
         "Input Y (EV from 203 nits)", "Distance from D65 in u′v′")
    for density in (spec.DENSITY_MIN, spec.DENSITY_MAX):
        mapped = sweep(blue, dict(compression_strength=1., compression_density=density), display=True)
        plot(f"Blue · full AP1 compression at Density {density:g}", ev, np.log2((mapped @ _Y) / (blue @ _Y)),
             "Input Y (EV from 203 nits)", "Δ Y (EV)")
    return curves, bool(np.all(np.diff(tone @ _Y) > 0.))


def _mixed(d):
    controls = pg01_fixtures.mixed() | pg01_fixtures.OUTPUT
    # Move the two low Tone sources apart even for layouts with a very small gap.
    controls.update(input_low_midtones_ev=-.25, input_midtones_ev=.25)
    return {name: float(np.clip(value, *d.limits[name])) for name, value in controls.items()}


def _responses(d, output, edits):
    angle, amount, nits = np.meshgrid(np.arange(0., 360., 5.), [.05, .3, .6, .95, 1.],
                                     [.05, .25, 1., 5., 18., 51., 100., 203., 500., 1000., 4000.])
    scene = _wheel(angle.ravel(), amount.ravel(), nits.ravel())
    batch = np.pad(scene, ((0, _BATCH - len(scene)), (0, 0)))

    def predict(settings):
        theta = ok_model.parameters(d, settings)
        return np.asarray(output(theta, batch))[:len(scene)]

    scale = np.maximum(np.max(np.abs(predict(edits)), axis=1, keepdims=True), 1.e-3)
    changes = []
    for name in spec.CONTROL_NAMES:
        low, high = d.limits[name]
        step = .005 * (high - low)
        left, right = max(low, edits[name] - step), min(high, edits[name] + step)
        diff = predict(edits | {name: right}) - predict(edits | {name: left})
        changes.append(diff / scale * (2. * step / (right - left)))

    # Signed cosine distinguishes duplicate edits from opposite edits. A zero
    # vector has no well-defined nearest neighbor and must remain visible.
    matrix = np.reshape(changes, (len(changes), -1))
    norm = np.linalg.norm(matrix, axis=1)
    normalized = matrix / np.where(norm > 0., norm, 1.)[:, None]
    cosine = normalized @ normalized.T
    np.fill_diagonal(cosine, 0.)
    records = {}
    for i, name in enumerate(spec.CONTROL_NAMES):
        j = int(np.argmax(np.abs(cosine[i])))
        records[name] = dict(rms=float(norm[i] / np.sqrt(matrix.shape[1])),
                             neighbor=spec.CONTROL_NAMES[j] if cosine[i, j] else None,
                             cosine=float(cosine[i, j]))
    return dict(controls=edits, response_samples=len(scene), responses=records)


@lru_cache(maxsize=12)
def _gamut(space, gamut):
    """Probe decoded RGB directly, including samples well outside the destination."""
    hue, nits, ratio, knee, density = (x.ravel() for x in np.meshgrid(
        np.arange(0., 360., 5.), [.001, 1., 36., 203., 1000., 5000.], [.25, .9, 1., 1.2, 4., 1.e4],
        [0., .65, spec.KNEE_MAX], [spec.DENSITY_MIN, 0., spec.DENSITY_MAX]))
    if space == "cam":
        light = np.asarray([spec.neutral(value) for value in nits])
        boundary = b16_capacity.capacity(hue, light, gamut)
    else:
        light = np.asarray(ok_model.neutral(nits, space))
        boundary = np.asarray(ok_model.capacity(hue, light, gamut, space))
    c = ratio * boundary
    angle = np.deg2rad(hue)
    points = np.column_stack((light, c * np.cos(angle), c * np.sin(angle)))

    @jax.jit
    def compress(points, knee, density, strength):
        return ok_model.compress(points, knee, density, strength, gamut, space)

    previous = c
    reverse = np.zeros(len(points), dtype=bool)
    for strength in (.25, .5, .75, 1.):
        result = compress(points, knee, density, strength)
        current = np.linalg.norm(np.asarray(result)[:, 1:], axis=1)
        reverse |= current > previous + _GAMUT_LIMIT * c
        previous = current
    decoded = ap1_guard.decode(chart.close(result)) if space == "cam" else ok_model.leave(result, space)
    rgb = np.asarray(decoded) @ (ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65).T
    floor = rgb.min(axis=1) / np.abs(rgb).max(axis=1)
    if not np.all(np.isfinite(floor)):
        raise ValueError(f"Nonfinite full Strength {space} / {gamut}")
    i = int(floor.argmin())
    return dict(samples=len(points), chroma_reversals=int(reverse.sum()), minimum=float(floor[i]),
                negative=int(np.sum(floor < -_GAMUT_LIMIT)), worst=dict(
                    hue=float(hue[i]), nits=float(nits[i]), ratio=float(ratio[i]),
                    knee=float(knee[i]), density=float(density[i])))


def _kernel(d, theta, batch, **options):
    function = partial(ok_model.grade, design=d, **options)
    inputs = jax.device_put((theta, batch))
    lowered = jax.jit(function).lower(*inputs)
    costs = lowered.cost_analysis()
    compiled = lowered.compile()
    jax.block_until_ready(compiled(*inputs))
    times = []
    for _ in range(_REPEATS):
        start = perf_counter()
        jax.block_until_ready(compiled(*inputs))
        times.append(perf_counter() - start)
    return compiled, dict(median_ms=float(np.median(times) * 1000.), samples=len(batch), repeats=_REPEATS,
                          flops=float(costs["flops"]) / len(batch),
                          transcendentals=float(costs.get("transcendentals", 0.)) / len(batch))


def _ulp_spread(theta, intermediate, inverse, source):
    """Perturb each AP1 channel by one float64 ULP in each direction and replay."""
    shifts = np.stack(np.meshgrid(*([[-1., 0., 1.]] * 3)), axis=-1).reshape(-1, 3)
    batch = np.broadcast_to(intermediate, (_BATCH, 3)).copy()
    perturbed = np.nextafter(intermediate, np.copysign(np.inf, shifts))
    batch[:len(shifts)] = np.where(shifts == 0., intermediate, perturbed)
    restored = np.asarray(inverse(theta, batch))[:len(shifts)]
    return float(np.max(np.ptp(restored, axis=0) / (1. + np.abs(source))))


def measure(d):
    """Probe one frozen model and layout independently of all chart grades."""
    scene = _signed_cube()
    edits = _mixed(d)
    theta = ok_model.parameters(d, edits)
    cost = {}
    forward, cost["open"] = _kernel(d, theta, scene)
    inverse, cost["inverse"] = _kernel(d, theta, scene, inverse=True)
    output, cost["output"] = _kernel(d, theta, scene, display=True)
    failures = []
    worst = {}

    def error(key, values, intermediate=None):
        values = np.asarray(values)
        residual = np.abs(values - scene) / (1. + np.abs(scene))
        index = int(residual.max(axis=1).argmax())
        worst[key] = dict(source=scene[index].tolist(), actual=values[index].tolist(),
                          error=float(residual[index].max()),
                          above_limit=int(np.sum(residual.max(axis=1) > _INVERSE_LIMIT)))
        if intermediate is not None:
            point = np.asarray(intermediate)[index]
            worst[key].update(graded=point.tolist(), ulp_spread=_ulp_spread(theta, point, inverse, scene[index]))
        return worst[key]["error"]

    reset = error("reset", forward(ok_model.parameters(d, {}), scene))
    graded = forward(theta, scene)
    roundtrip = error("forward", inverse(theta, graded), graded)
    reverse = error("reverse", forward(theta, inverse(theta, scene)))
    for key, value in (("reset", reset), ("forward then inverse", roundtrip), ("inverse then forward", reverse)):
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite {key} on the signed cube")
        if value > _INVERSE_LIMIT:
            failures.append(key)
    curves, monotone = _curves(d, forward, output)
    if not monotone:
        failures.append("Tone monotonicity")
    gamuts = {key: _gamut(d.space, key) for key in ap1_guard.GAMUTS}
    for key, row in gamuts.items():
        if row["negative"]:
            failures.append(key + " full Strength")
        if row["chroma_reversals"]:
            failures.append(key + " chroma reversal")
    if d.space == "cam":
        table_bytes = b16_capacity.tables().nbytes
    elif d.space == "jmh":
        table_bytes = ok_jmh.tables().nbytes
    else:
        table_bytes = sum(ok_space._table(gamut).nbytes for gamut in gamuts)
    return dict(reset_error=reset, inverse_error=roundtrip, reverse_error=reverse, tone_monotone=monotone,
                table_bytes=table_bytes,
                samples=len(scene), cost=cost, curves=curves, gamuts=gamuts, failures=failures, worst=worst,
                **_responses(d, output, edits))
