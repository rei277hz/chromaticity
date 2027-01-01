"""Measure the two shadow edits in native J and in signed open AP1."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import jmh_black_toe_model as model, jmh_control_study as control, jmh_controls as mc
from . import jmh_joint as joint, jmh_probes as probes, jmh_shadow as sh, jmh_trio as tri
from . import jmh_trio_census as census, jmh_trio_study as study


LEVEL, BRIGHTNESS, MID, MID_CONTRAST = tri.LEVEL, sh.LOW, study.MID, tri.MID
AXES = ("black", "brightness")
PHYSICAL = (LEVEL, BRIGHTNESS, MID, MID_CONTRAST)
TARGETS = (.1, .2)
TOE_STEPS = (-.25, -.5, .25, .5)
EXPOSURES = np.linspace(-9., -3., 97, endpoint=False)


def response(gram):
    """Compare both directions after accounting for their shared Midtones neighbors."""
    scale = np.sqrt(np.maximum(0., np.diag(gram)))
    divisor = np.where(scale > 1.e-12, scale, 1.)
    cosine = gram / divisor[:, None] / divisor
    unique = []
    for i in (0, 1):
        rest = np.arange(4) != i
        link = cosine[i, rest]
        explained = link @ np.linalg.pinv(cosine[rest][:, rest], hermitian=True, rcond=1.e-12) @ link
        unique.append(float(np.clip(1. - explained, 0., 1.)) if scale[i] > 1.e-12 else 0.)
    return dict(overlap=[float(min(1., abs(cosine[0, 1])))], unique=unique,
                rms=(scale[:2] / np.sqrt(3.)).tolist())


def _groups(delta, scene, mass):
    weighted = delta * np.sqrt(mass)[None, :, None]
    signed = (scene < 0.).any(axis=1)
    groups = {}
    for label, mask in (("all", np.ones(len(mass), bool)), ("signed", signed), ("nonnegative", ~signed)):
        if not mask.any():
            continue
        rows = weighted[:, mask, :]
        flat = rows.reshape(4, -1)
        stats = response(flat @ flat.T)
        energy = np.sum(rows[:2]**2, axis=2)
        total = energy.sum(axis=1)
        peaks = energy.max(axis=1)
        remains = np.ones(len(rows[0]), bool)
        if np.any(peaks > 0.):
            remains[energy[peaks > 0.].argmax(axis=1)] = False
        trim = rows[:, remains].reshape(4, -1)
        groups[label] = dict(stats, samples=int(mask.sum()), weight=float(mass[mask].sum()),
                             max_pixel_fraction=float(max(peaks / np.where(total > 0., total, 1.))),
                             without_peaks=response(trim @ trim.T) if remains.any() else None)
    return groups


def _aggregate(rows):
    largest = max(row["max_pixel_fraction"] for row in rows)
    trimmed = [row["without_peaks"] for row in rows if row["without_peaks"] is not None]
    return dict(study.aggregate(rows), max_pixel_fraction=largest,
                without_peaks=study.aggregate(trimmed) if trimmed else None,
                samples=sum(row["samples"] for row in rows), looks=len(rows))


@lru_cache(maxsize=32)
def _chart(name, full, chart, validation, profile, primary_grades, validation_grades):
    args = SimpleNamespace(chart=chart, validation=validation, profile=profile, primary_grades=primary_grades,
                           validation_grades=validation_grades)
    if not full:
        scene, mass, _ = control.samples(args, name, "train")
        return {"train": (scene, mass)}
    primary, pm, _, holdout = census._read(args, name, False)
    validation, vm, _, _ = census._read(args, name, True)
    return {split: probes._supported((scene, mass)) for split, scene, mass in (
        ("train", primary[~holdout], pm[~holdout]),
        ("holdout", primary[holdout], pm[holdout]),
        ("validation", validation, vm),
    )}


def _jacobian(d, v, *, toe=False):
    # The internal positive direction always lifts. For Toe, measure RMS
    # per stop of initial slope y/x instead of per EV of the low input.
    scale = 1.
    if toe:
        depth = mc._depth(v.get(BRIGHTNESS, 0.))
        r = mc._WHITE * (mc._LOW * 2.**depth / 100.)**(1. / mc._GAMMA)
        scale = 1. / (.42 * mc._GAMMA * (1. - r))
    if d.key != "current":
        settings, step = probes._perturb(d, v, PHYSICAL)
        return settings, step, np.diag([1., -scale, 1., 1.])
    settings, step = probes._perturb(d, v, study.physical("current"))
    wanted = study.jacobian(tri.BASELINE, v)[[0, 2 if toe else 1, 3, 4]]
    if abs(wanted[1, 1]) < 1.e-12:
        raise ValueError("Reference shadow edit has zero horizontal motion")
    wanted[1] /= -wanted[1, 1]
    wanted[1] *= scale
    return settings, step, wanted


def local(d, v, chart, *, toe=False):
    settings, step, transform = _jacobian(d, v, toe=toe)
    # Match across looks to avoid recompiling for unweighted chart masks.
    block = probes._BLOCK if "validation" in chart else 1024

    def derivative(scene, mass):
        part = np.empty((4, len(scene), 3))
        for i in range(0, len(scene), block):
            rgb = scene[i:i + block]
            padded = np.pad(rgb, ((0, block - len(rgb)), (0, 0)), mode="edge")
            pixels = np.asarray(probes._render_changes(d, settings, padded)[-1])[:, :len(rgb)]
            physical = (pixels[1::2] - pixels[::2]) / step[:, None, None]
            part[:, i:i + len(rgb)] = (transform @ physical.reshape(len(step), -1)).reshape(4, len(rgb), 3)
        if not np.isfinite(part).all():
            raise ValueError("Nonfinite signed AP1 response")
        return _groups(part, scene, mass)
    return {split: derivative(*sample) for split, sample in chart.items()}


def _curve(d, controls):
    return mc.curve(controls) if d.key == "current" else model.curve(d, controls)


def _black(d, j, level):
    return tri.black(tri.BASELINE, {LEVEL: level}, j) if d.key == "current" else model.black(d, j, level)


def _move(d, v, direction, delta, *, toe=False):
    _, _, (lo, hi) = mc._context(v)
    dest = mc._checked(v.get(BRIGHTNESS, 0.) - direction * delta, (lo, hi))
    if d.key != "current":
        return v | {BRIGHTNESS: dest}
    start = _curve(d, v)[0][1]
    step = np.log2(start / mc._j(mc._LOW_N * 2.**dest))
    return joint.matched(tri.BASE, v, "toe", -step) if toe else joint.matched(tri.BASE, v, "brightness", step)


def _reference_travel(d, v, direction, room, *, toe=False):
    """Bound the connected Round 002 path before reaching the physical contrast limits."""
    try:
        _move(d, v, direction, room, toe=toe)
        return room
    except ValueError:
        # Only needed for the reference calibration. Evaluate both ends of
        # each edit with the original checked coordinate mapping.
        lo, hi = 0., room
        for _ in range(28):
            test = (lo + hi) * .5
            try:
                _move(d, v, direction, test, toe=toe)
            except ValueError:
                hi = test
            else:
                lo = test
        return lo


def _calibrate(measure, room):
    """Match the targets along the first available, increasing interval of edits."""
    requests = {}
    outcome = "travel"
    if room <= 1.e-10:
        return requests, outcome, 0.
    # This is offline calibration, with the exact limit included.
    # Do not flatten reversals by clamping or accept a later second solution.
    last, previous = 0., 0.
    for delta in np.geomspace(min(5.e-5, room), room, 64):
        try:
            gain = measure(float(delta))
        except ValueError:
            break
        if not np.isfinite(gain) or gain <= previous:
            outcome = "reversal"
            break
        for i, target in enumerate(TARGETS, 1):
            if previous < target <= gain + 1.e-12:
                xx = float(last + (delta - last) * (min(gain, target) - previous) / (gain - previous))
                measured = measure(xx)
                if abs(measured / target - 1.) > .02:
                    outcome = "calibration"
                    # A curvature bend can invalidate coarse linear interpolation.
                    # Use a bounded bracket only in this offline check.
                    low, high = last, delta
                    for _ in range(12):
                        xx = float((low + high) * .5)
                        measured = measure(xx)
                        if abs(measured / target - 1.) <= .02:
                            break
                        if measured < target:
                            low = xx
                        else:
                            high = xx
                if abs(measured / target - 1.) <= .02:
                    requests[i] = (xx, measured)
        last, previous = delta, gain
        if gain >= TARGETS[-1]:
            break
    return requests, outcome, previous


def _ramp(d, v):
    curve = _curve(d, v)
    mid = curve[0][2]
    low = np.unique(np.r_[np.geomspace(mid * 1.e-7, mid, 1025), np.linspace(0., mid, 1025), curve[0][:2]])
    high = np.linspace(mid, 100., 257)
    x = np.r_[low, high[1:]]
    native = control.tone(x, curve)
    ev = np.log2(np.maximum(mc.nits(native), 1.e-30) / control.REFERENCE)
    band = (ev >= -9.) & (ev < -3.)
    if not band.any():
        raise ValueError("No neutral broad-shadow samples")
    return x, native, ev, band, slice(len(low) - 1, None)


def finite(d, v, *, toe=False):
    """Match broad lift for either path. Also measure fixed slope steps on the Toe path."""
    level = v.get(LEVEL, 0.)
    x, native, ev, band, upper = _ramp(d, v)
    # Use the same evenly spaced pre-Black output EVs for every curve.
    # The native full ramp also checks behavior outside the requested band.
    before = _black(d, native, level)
    band_x = np.interp(EXPOSURES, ev, x)
    band_native = control.tone(band_x, _curve(d, v))
    band_y = _black(d, band_native, level)
    ev_ref = mc.nits(before[upper])
    row = dict(edits=[], errors=[], travel={}, blocked=0, weak=0, wrong=0, progression=0,
               spill=0., effect_j=None, profiles={})
    leaks, raw_leaks = [], []

    def record(axis, direction, size, kind):
        row["errors"].append([axis, direction, size, kind])
        row[kind] += 1

    def motion(dest, direction):
        target_native = control.tone(x, _curve(d, dest))
        target = _black(d, target_native, dest.get(LEVEL, 0.))
        gain = direction * (target - before)
        if not np.isfinite(gain).all() or np.any(np.diff(target) < -1.e-9):
            raise ValueError("A legal shadow edit produced an invalid neutral curve")
        spill = np.log2(mc.nits(target[upper]) / ev_ref)
        return gain, float(np.sqrt(np.mean(spill**2)))

    if toe:
        # Fixed slope requests have their own coverage, independent of the
        # matched 0.1 / 0.2 stops over the broad shadow band. A positive Toe
        # step deepens, so both slope and band changes should be negative.
        pos = v.get(BRIGHTNESS, 0.)
        start = _curve(d, v)[3][0]
        row["toe_steps"] = []
        for step in TOE_STEPS:
            delta = mc._source(mc._depth(pos) + step) - pos
            direction = -1 if step > 0. else 1
            try:
                dest = _move(d, v, direction, abs(delta), toe=True)
            except ValueError:
                row["toe_steps"].append(dict(toe=step, blocked=True))
                continue
            curve = _curve(d, dest)
            gain, spill = motion(dest, direction)
            slope = float(np.log2(curve[3][0] / start))
            if abs(slope + step) > 1.e-9 or abs(gain[0]) > 1.e-10:
                raise ValueError("Toe edit changed the floor or missed its requested slope")
            moved = _black(d, control.tone(band_x, curve), level)
            amount = float(np.mean(np.log2((moved - level) / (band_y - level))))
            row["toe_steps"].append(dict(toe=step, slope=slope, band=amount, controls=dest, blocked=False,
                                         spill=spill, wrong=bool(gain.min() < -1.e-6)))

    for axis in AXES:
        for direction in (-1, 1):
            details = dict(reason=None, achieved=None, available=None)
            row["travel"][f"{axis}:{direction:+d}"] = details
            if axis == "black":
                lo, hi = d.limits[LEVEL]
                room = hi - level if direction > 0 else level - lo
                details.update(available=float(room), achieved=min(2., float(room)))
                if room <= 1.e-9:
                    details["reason"] = "floor endpoint"
                    continue
                small = min(1., float(room) / 2.)
                brackets = {n: (small * n, small * n) for n in (1, 2)}
            else:
                _, _, (lo, hi) = mc._context(v)
                pos = v.get(BRIGHTNESS, 0.)
                room = pos - lo if direction > 0 else hi - pos
                if d.key == "current":
                    room = _reference_travel(d, v, direction, room, toe=toe)

                def measure(delta):
                    dest = _move(d, v, direction, delta, toe=toe)
                    band_moved = _black(d, control.tone(band_x, _curve(d, dest)), level)
                    return direction * float(np.mean(np.log2((band_moved - level) / (band_y - level))))

                brackets, cause, achieved = _calibrate(measure, float(room))
                details.update(available=float(room), achieved=achieved, reason=cause if len(brackets) < 2 else None)

            previous = None
            for n in (1, 2):
                if n not in brackets:
                    record(axis, direction, n, "blocked")
                    continue
                delta, amount = brackets[n]
                dest = (v | {LEVEL: level + direction * delta} if axis == "black" else
                        _move(d, v, direction, delta, toe=toe))
                gain, spill = motion(dest, direction)
                row["spill"] = max(row["spill"], spill)
                if gain.min() < -1.e-6:
                    record(axis, direction, n, "wrong")
                if axis == "black":
                    if abs(gain[0] - amount) > 1.e-9:
                        raise ValueError("Black Level changed the floor by the wrong amount")
                    effect = float(gain[0])
                    leaks.append(float(np.sqrt(np.mean(gain[band]**2))) / amount)
                    baseline = (tri.black(tri.BASELINE, dest, native[band])
                                - tri.black(tri.BASELINE, v, native[band]))
                    raw_leaks.append(float(np.sqrt(np.mean(baseline**2))) / amount)
                    progress = effect
                else:
                    if abs(gain[0]) > 1.e-10:
                        raise ValueError("Brightness change moved the black floor")
                    band_moved = _black(d, control.tone(band_x, _curve(d, dest)), level)
                    profile = direction * np.log2((band_moved - level) / (band_y - level))
                    row["profiles"][f"{direction:+d}:{n}"] = profile.tolist()
                    effect = float(np.max(direction * (band_moved - band_y)))
                    progress = float(np.mean(profile))
                if effect < .01:
                    record(axis, direction, n, "weak")
                if previous is not None and progress <= previous:
                    record(axis, direction, n, "progression")
                previous = progress
                row["effect_j"] = min(effect, row["effect_j"]) if row["effect_j"] is not None else effect
                row["edits"].append(dict(control=axis, direction=direction, size=n, delta=direction * delta,
                                         amount=amount, effect_j=effect, controls=dest))
                if toe and axis == "brightness":
                    row["edits"][-1]["toe"] = mc._depth(dest[BRIGHTNESS]) - mc._depth(pos)
    row["black_leak"] = float(np.mean(leaks)) if leaks else None
    row["raw_leak"] = float(np.mean(raw_leaks)) if raw_leaks else None
    return row


@lru_cache(maxsize=2)
def _accepted(toe):
    d = sh.design("current")
    starts = {"reset": {}, "mixed": sh.mixed(d)}
    starts.update({row["grade"]: row["controls"] for row in sh.frozen()["model"]["fits"]})
    return {look: finite(d, v, toe=toe)["profiles"] for look, v in starts.items()}


def _toe_summary(looks):
    result = {}
    for i, step in enumerate(TOE_STEPS):
        rows = [r["toe_steps"][i] for r in looks.values() if not r["toe_steps"][i]["blocked"]]
        result[f"{step:+.2f}"] = dict(
            blocked=len(looks) - len(rows), wrong=sum(e["wrong"] for e in rows),
            mean_band=float(np.mean([e["band"] for e in rows])) if rows else None,
            max_spill=max((e["spill"] for e in rows), default=None),
        )
    return result


def _finite_overlap(d, controls, edits, chart):
    """Actual small/large AP1 changes on validation samples, across shared steps."""
    original = sh.parameters(d, controls)
    points = [original] * 9
    for edit in edits:
        i = 1 + 4 * AXES.index(edit["control"]) + edit["size"] - 1 + (edit["direction"] + 1)
        points[i] = sh.parameters(d, edit["controls"])
    scene, mass = chart
    rendered = np.asarray(probes._render_changes(d, np.stack(points), scene)[-1])
    delta = (rendered[1:] - rendered[0]).reshape(2, 4, len(scene), 3)
    matches = []
    for k in range(4):
        rows = (delta[:, k] * np.sqrt(mass)[None, :, None]).reshape(2, -1)
        lengths = np.linalg.norm(rows, axis=1)
        matches.append(float(min(1., abs(rows[0] @ rows[1]) / np.prod(lengths))) if lengths.min() > 1.e-12 else None)
    return matches


def evaluate(args, key, fits, *, full=False, toe=False, design=model.design):
    """Compare a two-control model with the matching Round 002 reference movement."""
    expected = tuple(sh.frozen()["inputs"])
    fitted = {r["grade"]: r["controls"] for r in fits}
    if fitted.keys() != set(expected) or len(fits) != len(expected):
        raise ValueError("Expected all nine fitted research grades")
    args_key = tuple(getattr(args, k, None) for k in ("chart", "validation", "profile", "primary_grades", "validation_grades"))
    d = design(key)
    starts = {"reset": {}, "mixed": sh.mixed(d), **fitted}
    looks, shape, signals = {}, [], []
    accepted = _accepted(toe)
    for look, v in starts.items():
        chart_name = look if look in expected else expected[0]
        chart = _chart(chart_name, full, *args_key)
        row = dict(controls=v, measurements=local(d, v, chart, toe=toe), **finite(d, v, toe=toe))
        compare = accepted[look]
        errors = [float(np.mean((np.array(profile) - compare[name])**2))
                  for name, profile in row["profiles"].items() if name in compare]
        row["brightness_rmse"] = float(np.sqrt(np.mean(errors))) if errors else None
        row["brightness_matches"] = len(errors)
        if full:
            row["geometry"] = probes._geometry(_curve(d, v))[0]
            scene, mass, _ = control.samples(args, chart_name, "validation")
            row["finite_overlap"] = _finite_overlap(d, v, row["edits"], (scene, mass))
        shape.extend(errors)
        signals.extend(e["effect_j"] for e in row["edits"] if e["control"] == "brightness")
        looks[look] = row

    splits = study.SPLITS if full else ("train",)
    checks, groups, failures, penalty = {}, {}, [], 0.
    for split in splits:
        by_look = [row["measurements"][split] for row in looks.values()]
        check = checks[split] = _aggregate([m["all"] for m in by_look])
        groups[split] = {k: _aggregate([m[k] for m in by_look if k in m]) for k in ("signed", "nonnegative")
                         if any(k in m for m in by_look)}
        failures.extend(split + " " + fail for fail in study.gates(check))
        penalty += sum(max(gap, 0.) for gap in (check["mean_overlap"] - .80, check["max_overlap"] - .90,
                                               .15 - check["mean_unique"], .05 - check["min_unique"])) / len(splits)
    leak = float(np.mean([r["black_leak"] for r in looks.values() if r["black_leak"] is not None]))
    raw_leak = float(np.mean([r["raw_leak"] for r in looks.values() if r["raw_leak"] is not None]))
    summary = dict(checks["train"], black_leak=leak, raw_leak=raw_leak,
                   spill=max(r["spill"] for r in looks.values()), weakest_effect_j=min(signals, default=0.),
                   brightness_rmse=float(np.sqrt(np.mean(shape))) if shape else None, brightness_matches=len(shape))
    if toe:
        summary["toe_steps"] = _toe_summary(looks)
    for key_count in ("blocked", "weak", "wrong", "progression"):
        count = summary[key_count] = sum(row[key_count] for row in looks.values())
        if count:
            failures.append(key_count)
            penalty += count / 88.
    if summary["spill"] > .025:
        failures.append("midtones spill")
        penalty += summary["spill"] - .025
    if leak >= raw_leak - 1.e-10:
        failures.append("black spill")
        penalty += max(0., leak - raw_leak)
    return dict(design=key, looks=looks, checks=checks, groups=groups, summary=summary,
                failures=failures, penalty=penalty)
