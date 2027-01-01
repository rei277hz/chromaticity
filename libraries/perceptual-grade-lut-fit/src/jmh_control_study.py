"""Compare coordinates on the *same* rounded JMh spline. No curve or Grade fitting."""
import argparse
from functools import partial
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])

import jax
import numpy as np

from . import alt_order_run as run, b02_tone, b22_fit, control_curvature, jmh_controls as mc
from . import jmh_frozen, jmh_probes as probes, jmh_shadow as sh, linear, ok_jmh, ok_pair

FORMAT = "jmh-shadow-coordinates-v1"
CONTRAST = "shadow_contrast"
NEIGHBORS = ("input_midtones_ev", "midtone_contrast", "merged_black_level")
PHYSICAL = (sh.LOW, CONTRAST, *NEIGHBORS)
EDIT = ("brightness", "toe", *NEIGHBORS)
CRITERIA = ("direction", "isolation", "unique", "travel")
STEPS = (-.5, -.25, .25, .5)
REFERENCE = sh.spec.REFERENCE
# Half-open, equally spaced stops of *unedited output*, regardless of the moving source knot.
EV = np.arange(-17., 0., 1. / 16.)
BANDS = ((-16., -9., -3.), (-17., -10., -4.), (-15., -8., -2.))


def physical(values, pair):
    return values | {sh.LOW: pair[0], CONTRAST: pair[1]}


def tone(j, curve):
    """Positive branch of the native rational spline for vectorized edit probes."""
    x, y, rates, slopes = map(np.asarray, curve)
    i = np.searchsorted(x[1:-1], j, side="right")
    t = (np.minimum(j, x[-1]) - x[i]) / np.diff(x)[i]
    r, a, b = rates[i], slopes[i], slopes[i + 1]
    cross = t * (1. - t)
    z = (r * t**2 + a * cross) / (r + (a + b - 2. * r) * cross)
    return np.where(j > x[-1], y[-1] + slopes[-1] * (j - x[-1]), y[i] + np.diff(y)[i] * z)


def checked(key, values):
    b, t = mc.encode(key, values)
    pair = mc.decode(key, values, b, t)
    error = max(abs(value - values.get(name, 0.)) for value, name in zip(pair, PHYSICAL[:2], strict=True))
    if not np.isfinite(error) or error > 1.e-9:
        raise ValueError(f"{key} did not preserve the original controls")
    return physical(values, pair), error


def jacobian(key, values):
    """Pull the physical Grade responses back to edits holding the other UI values fixed."""
    b, t = mc.encode(key, values)
    base = np.array([values.get(name, sh.DEFAULTS[name]) for name in PHYSICAL])
    jac = np.eye(len(PHYSICAL))
    for k in range(4):
        samples = []
        for delta in (-1.e-5, 1.e-5):
            moved = values if k < 2 else values | {PHYSICAL[k]: base[k] + delta}
            try:
                pair = mc.decode(key, moved, b + (delta if k == 0 else 0.), t + (delta if k == 1 else 0.))
                samples.append((delta, np.array(pair)))
            except ValueError:
                samples.append((0., base[:2]))
        (a, lo), (z, hi) = samples
        if a == z:
            raise ValueError(f"No independent local edit of {EDIT[k]} in {key}")
        jac[k, :2] = (hi - lo) / (z - a)
    return jac


def response(key, values, changes, weights, shadows):
    jac = jacobian(key, values)
    delta = (jac @ changes.reshape(len(PHYSICAL), -1)).reshape(changes.shape)
    summary = probes._summarize(EDIT, delta, weights, shadows)
    vectors = (delta * np.sqrt(weights)[None, :, None]).reshape(len(EDIT), -1)
    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / np.where(norms > 1.e-12, norms, 1.)[:, None]
    overlap = unit @ unit.T
    result = {}
    for i, name in enumerate(EDIT[:2]):
        item = summary[name]
        result[name] = dict(item, black_cosine=float(overlap[i, -1]),
                            mid_cosine=float(overlap[i, 2]), contrast_cosine=float(overlap[i, 3]),
                            physical=jac[i, :2].tolist())
        if norms[i] < 1.e-12:
            result[name].update(unique=0., reach=0.)
    return dict(result, cosine=float(overlap[0, 1]),
                unique=min(r["unique"] for r in result.values()), reach=min(r["reach"] for r in result.values()))


def bands(brightness, toe, limits):
    """Keep absolute response with cancellation and leakage fractions to expose dead controls."""
    low, split, high = limits
    deep = (EV >= low) & (EV < split)
    broad = (EV >= split) & (EV < high)
    upper = EV >= high
    rms = lambda x: float(np.sqrt(np.mean(x**2)))
    b, t = brightness[:, broad], toe[:, deep]
    useful = rms(np.maximum(t, 0.))
    leak = rms(toe[:, broad | upper])
    # Count both relative wrong-way energy and how often the control runs backwards.
    def correct(curves):
        positive = float(np.maximum(curves, 0.).sum())
        energy = float(np.abs(curves).sum())
        return .5 * (positive / max(energy, 1.e-12) + float(np.mean(curves > 1.e-6)))

    # At a 0.25-stop black-slope change, a response under 0.025 EV in the intended
    # band gets proportionally less credit, even when perfectly isolated.
    # Brightening reverses below the low destination on tangent-only paths.
    # A broad-band-only direction test misses that entire region.
    full = brightness[:, broad | deep]
    return dict(direction=.5 * (correct(full) + correct(t)), broad_direction=.5 * (correct(b) + correct(t)),
                deep_reversed=float(np.mean(brightness[:, deep] < -1.e-6)),
                wrong_way=float(np.maximum(-full, 0.).sum() / max(np.abs(full).sum(), 1.e-12)),
                isolation=useful / max(useful + leak, .025),
                reversed=float(np.mean(b < -1.e-6)), toe_reversed=float(np.mean(t < -1.e-6)),
                brightness_rms=rms(b), toe_rms=rms(t), leakage=leak, mid_rms=rms(toe[:, upper]),
                deep_brightness_rms=rms(brightness[:, deep]))


def finite(key, values, source):
    b, t = mc.encode(key, values)
    bounds = mc.limits(key, values)
    brightness, toe = [], []
    blocked, weak = [], []
    edits = []
    for name in EDIT[:2]:
        for step in STEPS:
            # 5 and 10 percent of Brightness travel. Match Toe by actual black slope.
            delta = step * .2 * (bounds[0][1] - bounds[0][0]) if name == "brightness" else step
            try:
                pair = (mc.decode(key, values, b + delta, t) if name == "brightness"
                        else mc.matched(key, values, step))
            except ValueError:
                blocked.append([name, delta])
                continue
            changed = physical(values, pair)
            curve = mc.curve(changed)
            if name == "toe":
                new_b = mc.encode(key, changed)[0]
                depth = np.log2(mc.curve(values)[3][0] / curve[3][0])
                if abs(depth - step) > 1.e-8 or abs(new_b - b) > 1.e-8:
                    raise ValueError(f"Unmatched Toe in {key}")
            change = np.log2(mc.nits(tone(source, curve)) / REFERENCE) - EV
            if not np.isfinite(change).all():
                raise ValueError(f"Nonfinite ramp for {key}")
            signed = change * np.sign(step) * (1. if name == "brightness" else -1.)
            band = (EV >= -9.) & (EV < -3.) if name == "brightness" else (EV >= -16.) & (EV < -9.)
            if np.mean(np.maximum(signed[band], 0.)) < .01:
                weak.append([name, delta])
            (brightness if name == "brightness" else toe).append(signed)
            edits.append(dict(control=name, delta=delta, pair=list(pair)))
    # An unavailable direction earns no travel credit and cannot look perfectly isolated.
    bright = np.array(brightness or [np.zeros_like(EV)])
    dark = np.array(toe or [np.zeros_like(EV)])
    primary, lower, higher = [bands(bright, dark, r) for r in BANDS]
    room = [[(value - lo) / (hi - lo), (hi - value) / (hi - lo)]
            for value, (lo, hi) in zip((b, t), bounds, strict=True)]
    return dict(**primary, lower=lower, higher=higher, bounds=bounds, start=[b, t], room=room,
                blocked=blocked, weak=weak, edits=edits, travel=1. - (len(blocked) + len(weak)) / (2 * len(STEPS)))


def samples(args, grade, split):
    item = sh.frozen()["inputs"][grade]
    outside = split == "validation"
    chart = args.validation if outside else args.chart
    path = (args.validation_grades if outside else args.primary_grades) / (grade + ".exr")
    info = item["validation" if outside else "training"]
    src, _, mass, actual = b22_fit.inputs(chart, path, args.profile, info["mode"], "photo", 512 if outside else 256)
    if actual != info:
        raise ValueError("Changed JMh chart, photographic weights or grade")
    if not outside:
        mass = np.where(src.holdout == (split == "holdout"), mass, 0.)
    scene, weight = probes._supported((src.pixels @ linear.XYZ_D65_TO_AP1.T, mass))
    idx, weight = control_curvature.sample(weight)
    scene = scene[idx]
    y = scene @ linear.AP1_TO_XYZ_D65[1]
    shadows = np.all(scene >= 0., axis=1) & (y >= 2.**-10) & (y <= 2.**-3)
    return scene, weight, shadows


def derivatives(d, values, scene):
    settings, differences = probes._perturb(d, values, PHYSICAL)
    pixels = np.asarray(probes._render_changes(d, settings, scene)[-1])
    return (pixels[1::2] - pixels[::2]) / differences[:, None, None]


@partial(jax.jit, static_argnames=("d",))
def _roundtrip(d, params):
    def one(theta):
        out = sh.grade(theta, probes._RAMPS, design=d)
        return out, sh.grade(theta, out, design=d, inverse=True)
    return jax.vmap(one)(params)


def check_ramps(d, values):
    """Compare the real signed pixel path at reset, mixed and each look for every mapping."""
    controls = [checked(key, values) for key in mc.IDS]
    params = np.stack([sh.parameters(d, point) for point, _ in controls])
    opened, recovered = map(np.asarray, _roundtrip(d, params))
    i = mc.IDS.index("current")
    error = np.max(np.abs(opened - opened[i]) / (1. + np.abs(opened[i])), axis=(1, 2))
    undo = np.max(np.abs(recovered - probes._RAMPS) / (1. + np.abs(probes._RAMPS)), axis=(1, 2))
    if not np.isfinite([error, undo]).all() or error.max() > 2.e-8 or undo.max() > max(2.e-8, undo[i] * 1.01):
        raise ValueError(f"Changed signed ramp behavior {error.max()} / {undo.max()} (reference {undo[i]})")
    return {k: dict(parameter_error=float(controls[i][1]), pixel_error=float(error[i]), inverse=float(undo[i]))
            for i, k in enumerate(mc.IDS)}


def aggregate(rows):
    fields = (*CRITERIA, "broad_direction", "wrong_way", "deep_reversed", "reach", "reversed",
              "toe_reversed", "leakage", "brightness_rms", "toe_rms",
              "mid_rms", "deep_brightness_rms")
    return {k: float(np.mean([r[k] for r in rows])) for k in fields} | dict(
        blocked=sum(len(r["blocked"]) for r in rows), weak=sum(len(r["weak"]) for r in rows),
        limits=sum(min(pair) <= 1.e-6 for r in rows for pair in r["room"]),
        overlap=float(np.mean([abs(r["cosine"]) for r in rows])),
        lower=float(np.mean([r["lower"]["isolation"] for r in rows])),
        higher=float(np.mean([r["higher"]["isolation"] for r in rows])))


def rank(models):
    """Percentiles with midranks. Quantize away arithmetic differences between identical paths."""
    chosen = {}
    for family in ("fixed", "coupled"):
        group = [k for k, v in models.items() if v["family"] == family]
        for k in group:
            item = models[k]
            ranks = {}
            for metric in CRITERIA:
                candidates = np.round([models[n]["summary"][metric] for n in group], 9)
                x = round(item["summary"][metric], 9)
                ranks[metric] = float(((candidates < x).sum() + .5 * ((candidates == x).sum() - 1))
                                      / (len(group) - 1)) if len(group) > 1 else .5
            item.update(percentile=ranks, score=sum(ranks.values()) / len(ranks))
        chosen[family] = min(group, key=lambda k: (-models[k]["score"], -models[k]["summary"]["travel"],
                                                   -models[k]["summary"]["isolation"], k))
    return chosen


def decide(args):
    d = sh.design("current")
    _, grades = jmh_frozen.load(sh.frozen())
    controls = {"reset": {}, "mixed": sh.mixed(d), **grades}
    models = {k: dict(label=mc.label(k), family=mc.family(k), path=mc.path(k), looks={}) for k in mc.IDS}
    for grade, values in controls.items():
        scene, weights, shadows = samples(args, grade if grade in grades else next(iter(grades)), "train")
        changes = derivatives(d, values, scene)
        curve = sh.curve(d, sh.parameters(d, values))
        output = ok_jmh.neutral(REFERENCE * np.exp2(EV))
        source = np.asarray(b02_tone.remap(output, curve, 12, inverse=True))
        if not np.allclose(tone(source, mc.curve(values)), output, rtol=1.e-10, atol=1.e-10):
            raise ValueError("Neutral EV ramp disagrees with the Grade")
        checks = check_ramps(d, values)
        for k, model in models.items():
            row = finite(k, values, source)
            row.update(response(k, values, changes, weights, shadows))
            row.update(checks[k])
            model["looks"][grade] = row
    for model in models.values():
        model["summary"] = aggregate([model["looks"][g] for g in grades])
    broad = {k: dict(family=m["family"], summary=dict(m["summary"], direction=m["summary"]["broad_direction"]))
             for k, m in models.items()}
    return dict(format=FORMAT, models=models, **rank(models), broad_only=rank(broad), bands=BANDS, settings={
        g: {k: v.get(k, sh.DEFAULTS[k]) for k in (*PHYSICAL, "white_contrast", "input_highlights_ev")}
        for g, v in controls.items()}, layout=d.layout, calibration=ok_jmh.calibration())


def confirm(args):
    decision = run.read(args.decision)
    if decision["format"] != FORMAT:
        raise ValueError("Invalid JMh controls decision")
    d = sh.design("current")
    _, grades = jmh_frozen.load(sh.frozen())
    keys = ("current", decision["fixed"], decision["coupled"])
    models, fits = {}, {}
    for key in keys:
        models[key] = dict(landmarks=sh.frozen()["model"]["grid"])
        fits[key] = {r["grade"]: dict(r, controls=checked(key, r["controls"])[0])
                     for r in sh.frozen()["model"]["fits"]}
    confirmation = {}
    for split in ("holdout", "validation"):
        rows = {}
        for grade, values in grades.items():
            scene, weights, shadows = samples(args, grade, split)
            changes = derivatives(d, values, scene)
            rows[grade] = {k: response(k, values, changes, weights, shadows) for k in keys}
        confirmation[split] = rows
    args.grades = [(args.primary_grades / (name + ".exr"), args.validation_grades / (name + ".exr"))
                   for name in grades]
    replay = ok_pair.replay_models(args, sh.frozen()["inputs"], models, fits, detailed=True,
                                   designs=dict.fromkeys(keys, d), parameters=sh.parameters)
    for name in ("inverse", "inverse64"):
        threshold = "2e-08" if name == "inverse64" else "0.001"
        counts = [replay[name][key]["thresholds"][threshold]["count"] for key in keys]
        if max(counts) != counts[0]:
            raise ValueError(f"Additional {name} misses at {threshold}: {counts}")
    return dict(format=FORMAT, sha256=sha256(args.decision.read_bytes()).hexdigest(),
                confirmation=confirmation, replay=replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "profile", "primary-grades", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("decision", "validation", "validation-grades"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    run.save(args.output_dir, confirm(args) if args.decision else decide(args))
