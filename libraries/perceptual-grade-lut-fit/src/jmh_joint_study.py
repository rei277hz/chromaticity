"""Eliminate unusable joint shadow coordinates before independent replay and scene selection."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])

import numpy as np
from . import alt_order_run as run, b02_tone, jmh_control_study as study, jmh_controls as old
from . import jmh_frozen, jmh_joint as joint, jmh_probes as probes, jmh_shadow as sh, ok_jmh, ok_pair

FORMAT = "jmh-joint-002"
REFERENCES = ("current", "crossing-6")
CONTROLS = study.EDIT[:2]
MID = "midtone_contrast"
EPS = 1.e-6


def recovered(key, values):
    if key in REFERENCES:
        return study.checked(key, values)[0]
    return joint.decode(key, values, *joint.encode(key, values))


def check_ramps(d, values):
    keys = (*REFERENCES, *joint.IDS)
    settings = [recovered(k, values) for k in keys]
    errors = [max(abs(v.get(n, 0.) - values.get(n, 0.)) for n in study.PHYSICAL) for v in settings]
    opened, undo = map(np.asarray, study._roundtrip(d, np.stack([sh.parameters(d, v) for v in settings])))
    pixel = np.max(np.abs(opened - opened[0]) / (1. + np.abs(opened[0])), axis=(1, 2))
    inverse = np.max(np.abs(undo - probes._RAMPS) / (1. + np.abs(probes._RAMPS)), axis=(1, 2))
    if (not np.isfinite([pixel, inverse, errors]).all() or max(errors) > 1.e-9
            or pixel.max() > 2.e-8 or inverse.max() > max(2.e-8, inverse[0] * 1.01)):
        raise ValueError("Changed frozen controls, signed Grade pixels or inverse")
    return {k: dict(parameter_error=errors[i], pixel_error=float(pixel[i]), inverse=float(inverse[i]))
            for i, k in enumerate(keys)}


def jacobian(key, values):
    """Vary the displayed controls, including Midtones and its compensated contrast."""
    b, t, m = joint.encode(key, values)
    mid = values.get("input_midtones_ev", 0.)
    jac = np.eye(5)
    for i in range(4):
        samples = []
        for sign in (-1., 1.):
            x = [b, t, mid, m]
            x[i] += sign * 1.e-5
            v = joint.decode(key, values | {"input_midtones_ev": x[2]}, x[0], x[1], x[3])
            samples.append(np.array([v.get(n, 0.) for n in study.PHYSICAL]))
        jac[i] = (samples[1] - samples[0]) / 2.e-5
    return jac


def response(key, values, changes, weights, shadows):
    if key in REFERENCES:
        return study.response(key, values, changes, weights, shadows)
    jac = jacobian(key, values)
    delta = (jac @ changes.reshape(5, -1)).reshape(changes.shape)
    summary = probes._summarize(study.EDIT, delta, weights, shadows)
    vectors = (delta[:2] * np.sqrt(weights)[None, :, None]).reshape(2, -1)
    cosine = (vectors[0] @ vectors[1]) / max(float(np.prod(np.linalg.norm(vectors, axis=1))), 1.e-30)
    return dict(cosine=float(cosine), unique=min(summary[c]["unique"] for c in CONTROLS),
                **{c: summary[c] for c in CONTROLS})


def historical(key, values, control, step):
    # Both historical Brightness sliders hold x fixed. They cannot match an x displacement.
    if control == "toe":
        return study.physical(values, old.matched(key, values, step))
    b, t = old.encode(key, values)
    lo, hi = old.limits(key, values)[0]
    return study.physical(values, old.decode(key, values, b + step * .2 * (hi - lo), t))


def finite(key, values, source):
    """Probe the ramp in original output EV and independently across the actual input knots."""
    original = old.curve(values)
    x, mid = original[0][1:3]
    native = np.r_[np.geomspace(1.e-7, mid, 1025), np.linspace(mid, 100., 257)]
    before = old.nits(study.tone(native, original))
    row = dict(edits=[], blocked=[], weak=[], wrong=[], progression=[], spill=0.)
    historical_map = key in REFERENCES
    row["start"] = (old if historical_map else joint).encode(key, values)
    curves = {}
    for i, control in enumerate(CONTROLS):
        band = ((study.EV >= -9.) & (study.EV < -3.) if i == 0
                else (study.EV >= -16.) & (study.EV < -9.))
        curves[control] = {}
        for step in study.STEPS:
            try:
                moved = (historical if historical_map else joint.matched)(key, values, control, step)
            except ValueError:
                row["blocked"].append([control, step])
                continue
            curve = old.curve(moved)
            start = row["start"]
            end = (old if historical_map else joint).encode(key, moved)
            delta = end[i] - start[i]
            if not historical_map:
                expected = step if i else -step
                if (abs(np.log2(curve[0][1] / x) - expected) > 1.e-9 or delta * step <= 0.
                        or max(abs(start[j] - end[j]) for j in range(3) if j != i) > 1.e-9):
                    raise ValueError(f"Unmatched {control} adjustment for {key}")
            sign = float(np.sign(step)) * (1. if i == 0 else -1.)
            motion = sign * np.log2(old.nits(study.tone(native, curve)) / before)
            ev = sign * (np.log2(old.nits(study.tone(source, curve)) / study.REFERENCE) - study.EV)
            if not np.isfinite(motion).all() or not np.isfinite(ev).all():
                raise ValueError("Nonfinite shadow ramp")
            wrong = float(np.mean(motion[native < mid] < -EPS))
            spill = float(np.mean(motion[native >= mid]**2)**.5)
            row["spill"] = max(row["spill"], spill)
            if wrong or np.min(ev[study.EV < np.log2(.18)]) < -EPS:
                row["wrong"].append([control, step])
            strength = float(np.mean(ev[band]))
            if strength < .01:
                row["weak"].append([control, step])
            row["edits"].append(dict(control=control, step=step, delta=delta, wrong=wrong,
                                     strength=strength, spill=spill,
                                     physical=[moved.get(k, 0.) for k in (sh.LOW, study.CONTRAST, MID)]))
            curves[control][step] = ev
        for small in (-.25, .25):
            series = curves[control]
            if small in series and small * 2 in series:
                gain = series[small * 2] - series[small]
                if np.mean(gain[band]) <= 0. or np.min(gain[study.EV < np.log2(.18)]) < -EPS:
                    row["progression"].append([control, small])
    signs = [np.array(list(series.values()) or [np.zeros_like(study.EV)]) for series in curves.values()]
    row.update(study.bands(*signs, study.BANDS[0]))
    return row


def summarize(model):
    rows = list(model["looks"].values())
    summary = {n: float(np.mean([r[n] for r in rows])) for n in
               ("isolation", "leakage", "brightness_rms", "toe_rms")}
    grades = [r for k, r in model["looks"].items() if k not in ("reset", "mixed")]
    summary.update(unique=float(np.mean([r["unique"] for r in grades])),
                   overlap=float(np.mean([abs(r["cosine"]) for r in grades])),
                   spill=max(r["spill"] for r in rows))
    failures = []
    for metric in ("blocked", "wrong", "weak", "progression"):
        summary[metric] = sum(len(r[metric]) for r in rows)
        if summary[metric]:
            failures.append(metric)
    summary["travel"] = 1. - (summary["blocked"] + summary["weak"]) / (8 * len(rows))
    for c in CONTROLS:
        travel = [abs(e["delta"] / e["step"]) for r in rows for e in r["edits"] if e["control"] == c]
        summary[c + "_travel"] = [min(travel), max(travel)] if travel else None
    if summary["spill"] > .025:
        failures.append("spill")
    model.update(summary=summary, failures=failures)


def select(models):
    """Prefer independent controls. Contrast with the most distinct passing response."""
    passing = {k: v["summary"] for k, v in models.items() if not v["failures"]}
    def metrics(k):
        s = passing[k]
        return tuple(round(v, 9) for v in (s["unique"], s["isolation"], s["brightness_rms"],
                                            s["toe_rms"], -s["spill"], -s["overlap"]))

    def dominates(a, b):
        return a != b and all(x >= y for x, y in zip(a, b, strict=True))

    points = {k: metrics(k) for k in passing}
    front = sorted((k for k in points if not any(dominates(p, points[k]) for p in points.values())),
                   key=lambda k: (tuple(-v for v in points[k]), k))
    finalists = {}
    for c in CONTROLS:
        distinct = {}
        # A single design can dominate every aggregate metric. A gentler
        # response may still be preferable, so include passing challengers.
        for k in front + sorted(points, key=lambda k: (tuple(-v for v in points[k]), k)):
            rows = models[k]["looks"].values()
            path = tuple(round(x, 9) for r in rows for e in r["edits"] if e["control"] == c
                         for x in e["physical"])
            distinct.setdefault(path, k)
        paths = list(distinct)
        if len(paths) > 1:
            origin = np.array(paths[0])
            paths = [paths[0], max(paths[1:], key=lambda p: np.linalg.norm(p - origin))]
        finalists[c] = [distinct[p] for p in paths]
    return dict(front=front, finalists=finalists)


def decide(args):
    d = sh.design("current")
    _, grades = jmh_frozen.load(sh.frozen())
    looks = {"reset": {}, "mixed": sh.mixed(d), **grades}
    models = {k: dict(info=joint.info(k), label=joint.label(k), looks={}) for k in joint.IDS}
    refs = {k: dict(label=old.label(k), looks={}) for k in REFERENCES}
    for look, values in looks.items():
        scene, weights, shadows = study.samples(args, look if look in grades else next(iter(grades)), "train")
        changes = study.derivatives(d, values, scene)
        output = ok_jmh.neutral(study.REFERENCE * np.exp2(study.EV))
        source = np.asarray(b02_tone.remap(output, sh.curve(d, sh.parameters(d, values)), 12, inverse=True))
        if not np.allclose(study.tone(source, old.curve(values)), output, rtol=1.e-10, atol=1.e-10):
            raise ValueError("Native Tone and study probe disagree")
        checks = check_ramps(d, values)
        for k, model in (models | refs).items():
            row = finite(k, values, source)
            row.update(response(k, values, changes, weights, shadows))
            model["looks"][look] = row | checks[k]
    for model in (models | refs).values():
        summarize(model)
    settings = {g: {k: v.get(k, sh.DEFAULTS[k]) for k in (*study.PHYSICAL, "white_contrast", "input_highlights_ev")}
                for g, v in looks.items()}
    return dict(format=FORMAT, models=models, references=refs, **select(models), settings=settings,
                layout=d.layout, calibration=ok_jmh.calibration())


def confirm(args):
    decision = run.read(args.decision)
    if decision["format"] != FORMAT or select(decision["models"])["finalists"] != decision["finalists"]:
        raise ValueError("Invalid frozen joint selection")
    d = sh.design("current")
    _, grades = jmh_frozen.load(sh.frozen())
    keys = list(dict.fromkeys([*REFERENCES, *sum(decision["finalists"].values(), [])]))
    models = {k: dict(landmarks=sh.frozen()["model"]["grid"]) for k in keys}
    fits = {k: {r["grade"]: dict(r, controls=recovered(k, r["controls"])) for r in sh.frozen()["model"]["fits"]}
            for k in keys}
    confirmation = {}
    for split in ("holdout", "validation"):
        rows = {}
        for grade, values in grades.items():
            scene, weights, shadows = study.samples(args, grade, split)
            changes = study.derivatives(d, values, scene)
            rows[grade] = {k: response(k, values, changes, weights, shadows) for k in keys}
        confirmation[split] = rows
    args.grades = [(args.primary_grades / (g + ".exr"), args.validation_grades / (g + ".exr")) for g in grades]
    replay = ok_pair.replay_models(args, sh.frozen()["inputs"], models, fits, detailed=True,
                                   designs=dict.fromkeys(keys, d), parameters=sh.parameters)
    for grade, row in replay["grades"].items():
        for split in confirmation:
            score = row[split]["double"]
            if any(abs(score[k] - score["current"]) > 1.e-9 for k in keys):
                raise ValueError(f"Frozen grade changed: {grade} / {split}")
        for precision, threshold in (("inverse64", "2e-08"), ("inverse", "0.001")):
            counts = [row[precision][k]["thresholds"][threshold]["count"] for k in keys]
            if max(counts) != counts[0]:
                raise ValueError(f"Additional inverse misses: {grade}, {precision} {counts}")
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
