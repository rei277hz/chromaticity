"""Freeze exact shadow curves for the offline, labeled two-control comparison."""

import argparse
import json
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import numpy as np
from . import jmh_black_toe_model as model, jmh_control_study as study, jmh_controls as mc, jmh_joint as joint
from . import jmh_shadow as sh, jmh_trio as trio

SAMPLES = 200


def _coefficients(design, controls):
    x, y, _, slopes = map(np.asarray, model.curve(design, controls))
    if not (np.isfinite([x, y, slopes]).all()
            and np.all(np.diff(x) > 0.)
            and np.all(np.diff(y) > 0.)
            and np.all(slopes > 0.)):
        raise ValueError("The shadow preview requires a finite invertible spline")
    return [x.tolist(), y.tolist(), slopes.tolist()]


def _at_zero(design, controls):
    # Only the automatic low tangent can depend on Black. Verify the
    # compact parameters used by the browser at the original floor and
    # another level to exercise combined edits without interpolating curves.
    l = controls.get(trio.LEVEL, 0.)
    gain = getattr(design, "gain", 0.)
    projected = _coefficients(design, controls | {trio.LEVEL: 0.})
    x = np.linspace(0., 100., 101)
    low, high = model.black_endpoint(design, 0.), model.black_endpoint(design, model.MAX_LEVEL)
    for level in (l, .63 * model.MAX_LEVEL):
        xx, yy, slopes = projected
        d = np.array(slopes)
        d[1] *= 2.**(gain * level / model.MAX_LEVEL)
        t = study.tone(x, (xx, yy, np.diff(yy) / np.diff(xx), d))
        e = low + (high - low) * (level / model.MAX_LEVEL)
        u = np.minimum(t / e, 1.)
        shown = t + level * (1. - u)**2 / (1. - u * level / e)
        actual = model.curve(design, controls | {trio.LEVEL: level})
        expected = model.black(design, study.tone(x, actual), level)
        np.testing.assert_allclose(shown, expected, atol=2.e-8, rtol=1.e-10)
    return projected


def candidates(design, controls, *, toe=False):
    """Sample the connected edit interval, holding the other control constant."""
    _, _, (lower, upper) = mc._context(controls)
    value = controls.get(sh.LOW, 0.)
    key = design.key
    if key == "current" or toe:
        limits = lower, upper
        depth = mc._depth(value)
        lower, upper = mc._depth(lower), mc._depth(upper)

        def move(delta):
            # Positive delta lifts, so log₂(x/y) decreases along the Toe path.
            if key == "current":
                if toe:
                    return joint.matched(trio.BASE, controls, "toe", -delta)
                return joint.matched(trio.BASE, controls, "brightness", delta)
            return controls | {sh.LOW: mc._checked(mc._source(depth - delta), limits)}

    else:
        depth = value

        def move(delta):
            return controls | {sh.LOW: mc._checked(value - delta, (lower, upper))}

    def travel(end):
        if abs(end) <= 1.e-13:
            return
        for t in np.linspace(0., end, SAMPLES + 1)[1:]:
            try:
                settings = move(float(t))
            except ValueError:
                # Do not jump across unavailable Toe or low-knot settings.
                break
            yield float(t), settings

    return [*reversed(list(travel(depth - upper))), (0., controls), *travel(depth - lower)]


def trace(design, row, *, toe=False, compare=False):
    v = row["controls"]
    samples = candidates(design, v, toe=toe)
    edits = {}
    value = v.get(sh.LOW, 0.)
    ref = design.key == "current"
    for e in row["edits"]:
        axis, direction, size = e["control"], e["direction"], e["size"]
        w = e["controls"]
        level = w.get(trio.LEVEL, 0.)
        name = axis + str(direction * size)
        if axis == "brightness":
            if level != v.get(trio.LEVEL, 0.):
                raise ValueError("Brightness shifted the black floor")
            low = w.get(sh.LOW, 0.)
            delta = (mc._depth(value) - mc._depth(low)) if ref or toe else value - low
            samples.append((delta, w))
        elif axis == "black":
            delta = 0.
            for name_only in (sh.LOW, "midtone_contrast", "shadow_contrast"):
                if w.get(name_only, 0.) != v.get(name_only, 0.):
                    raise ValueError("Black Level changed another displayed shadow setting")
        else:
            raise ValueError("Unknown shadow edit")
        edits[name] = [delta, level]
    slope_info = {}
    if toe or compare:
        for step in row["toe_steps"]:
            if step["blocked"]:
                continue
            w = step["controls"]
            delta = mc._depth(value) - mc._depth(w.get(sh.LOW, 0.))
            if (w.get(trio.LEVEL, 0.) != v.get(trio.LEVEL, 0.)
                    or not math.isclose(delta, -step["toe"], abs_tol=1.e-9)):
                raise ValueError("The measured edit changed the floor or missed the initial slope")
            name = "slope" + str(round(4. * delta))
            slope_info[name] = dict(band=step["band"], wrong=step["wrong"])
            if not toe:
                delta = value - w[sh.LOW]
            samples.append((delta, w))
            edits[name] = [delta, v.get(trio.LEVEL, 0.)]
    samples.sort(key=lambda s: s[0])
    for delta, v_i in samples:
        if not math.isfinite(delta):
            raise ValueError("Invalid shadow coordinate")
        if delta == 0. and v_i != v:
            raise ValueError("A zero shadow edit changed control settings")
    zeros = [i for i, (delta, _) in enumerate(samples) if delta == 0.]
    if not zeros:
        raise ValueError("Missing original pose")
    origin = zeros[0]
    for level, i in zip((0., model.MAX_LEVEL), (0, len(samples) - 1), strict=True):
        _at_zero(design, samples[i][1] | {trio.LEVEL: level})
    return dict(
        values=[[delta, *_coefficients(design, w | {trio.LEVEL: 0.})] for delta, w in samples],
        original=origin,
        black=v.get(trio.LEVEL, 0.),
        endpoint=model.black_endpoint(design, 0.),
        endpoint_max=model.black_endpoint(design, model.MAX_LEVEL),
        gain=getattr(design, "gain", 0.),
        edits=edits,
        slope_info=slope_info,
        errors=row["errors"],
    )


def build(decision, template, out, *, toe=False):
    if "current" not in decision["models"]:
        raise ValueError("Missing Round 002 reference")
    passing = decision["passing"]
    curves = {}
    records = dict(decision["models"])
    if toe:
        records["fixed-30"] = decision["brightness"]
    for key, report in records.items():
        d = model.design(key)
        uses_toe = toe and key != "fixed-30"
        p = report["probe"]
        looks = p["looks"]
        if set(looks) != {"reset", "mixed", *[r["grade"] for r in report["fits"]]}:
            raise ValueError(f"Incomplete starting looks for {key}")
        if key == "current":
            label = "Round 002 · Toe" if toe else "Round 002 · two gestures"
        elif toe and not uses_toe:
            label = "Shadow Brightness · Secant, 30 J Black"
        else:
            label = report["name"]
        curves[key] = dict(
            label=label, toe=uses_toe,
            looks={look: trace(d, row, toe=uses_toe, compare=toe) for look, row in looks.items()},
            stats=p["checks"],
            summary=p["summary"],
            fit=report["fit"],
            failures=report["failures"],
        )
    if any(set(row["looks"]) != set(curves["current"]["looks"]) for row in curves.values()):
        raise ValueError("Cannot compare designs with different starting looks")
    if any(key == "current" or curves[key]["failures"] for key in passing):
        raise ValueError("A failed design cannot pass")
    automatic = [k for k in decision["models"] if k != "current"]
    closest = min(automatic, key=lambda k: decision["models"][k].get("penalty", 0.))
    payload = dict(toe=toe, passing=passing, curves=curves, max_level=model.MAX_LEVEL,
                   initial=passing[0] if passing else closest)
    template = template.replace("__SHADOW_CONTROL__", "Toe" if toe else "Shadow Brightness")
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    out.mkdir(exist_ok=True, parents=True)
    (out / "index.html").write_text(template.replace("__DATA__", encoded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toe", action="store_true")
    for name in ("decision", "template", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    decision = json.loads(args.decision.read_bytes())
    build(decision, args.template.read_text(), args.output_dir, toe=args.toe)
    if args.toe:
        from . import jmh_black_toe_summary
        jmh_black_toe_summary.write(decision, args.output_dir)
