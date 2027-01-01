"""Study 006. Locate loss of precision in the open AP1 round trip at frozen settings."""
import argparse
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import warnings

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_shadow as sh, jmh_six_model as study, linear, ok_jmh, ok_pair


KEY = study.BASE
# Study 005 response-energy leaders. Indices are local to each chart.
PEAKS = {"ev0-rgc-5219-ev0-rgc-2383fix": ("validation", 48122), "ev0-2383fix": ("holdout", 18442)}
BOUND = .01


def inputs(args, name):
    """Retain zero-mass probes in the count and in all absolute maxima."""
    origin = sh.frozen()["inputs"][name]
    samples = []
    for path, folder, size, field in ((args.chart, args.primary_grades, 256, "training"),
                                      (args.validation, args.validation_grades, 512, "validation")):
        source = origin[field]
        chart, _, weights, actual = b22_fit.inputs(path, folder / (name + ".exr"), args.profile,
                                                   source["mode"], "photo", size)
        if actual != source or np.any(weights < 0.) or not np.isfinite(weights).all():
            raise ValueError("Changed JMh charts, grades or photographic weights")
        samples.append((chart, weights))
    scene = np.concatenate([c.pixels for c, _ in samples]) @ linear.XYZ_D65_TO_AP1.T
    mass = np.concatenate([w for _, w in samples])
    holdout = samples[0][0].holdout
    split = np.concatenate((np.where(holdout, "holdout", "train"), np.repeat("validation", 512**2)))
    return scene, mass / mass.sum(), split


def error(source, result):
    """Same normalized maximum channel error used to measure the frozen study."""
    x, y = np.asarray(source, float), np.asarray(result, float)
    values = np.max(np.abs(y - x) / (1. + np.abs(x)), axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite open AP1 replay")
    return values


def replay(d, kernels, theta, scene):
    """Round scene and controls once. Change only the indicated path to single precision."""
    forward32, inverse32, _ = kernels
    t, x = theta.astype(np.float32), scene.astype(np.float32)
    promoted = t.astype(float)

    def back64(rgb):
        return np.asarray(ok_pair._grade(promoted, rgb.astype(float), design=d, inverse=True))

    exact = np.asarray(ok_pair._grade(promoted, x.astype(float), design=d))
    stored = exact.astype(np.float32)
    opened = np.asarray(forward32(t, x))
    if not np.isfinite(opened).all() or opened.dtype != np.float32:
        raise ValueError("Expected a finite materialized single-precision intermediate")
    errors = dict(rounded64=error(x, back64(exact)), cast=error(x, back64(stored)),
                  forward32=error(x, back64(opened)), inverse32=error(x, inverse32(t, stored)),
                  full32=error(x, inverse32(t, opened)))
    return x, exact, opened, errors


def neighbors(values):
    """Six representable one-channel neighbors of each stored AP1 color."""
    if values.dtype != np.float32 or values.ndim != 2 or values.shape[-1] != 3:
        raise ValueError("Expected stored float32 AP1 triples")
    directions = np.concatenate((np.eye(3), -np.eye(3))).astype(np.float32)
    x = values[:, None, :]
    toward = np.where(directions > 0., np.float32(np.inf), np.float32(-np.inf))
    return np.where(directions != 0., np.nextafter(x, toward), x)


def cones(ap1):
    """The relative distance to cone zero accounts for cancellation in the RGB dot product."""
    cone = ap1 @ ok_jmh._TO_CONES.T
    scale = np.abs(ap1) @ np.abs(ok_jmh._TO_CONES.T)
    return cone, np.abs(cone) / np.where(scale > 0., scale, 1.)


@partial(jax.jit, static_argnames=("design", "inverse"))
def trace(theta, scene, *, design, inverse=False):
    states = {}
    value = sh.grade(theta, scene, design=design, inverse=inverse, trace=states)
    return value, {name: states[name] for name in ("linear", "enter", *design.order)}


def inspect(d, theta, source, exact, opened):
    """Compare stages in double precision with the stored float32 AP1 as the only difference."""
    size = len(source)
    # Bound the trace cache independently of the number of extreme colors in each grade.
    n = 1 << max(4, (size - 1).bit_length())
    t = theta.astype(np.float32).astype(float)
    x = np.pad(source.astype(float), ((0, n - size), (0, 0)), mode="edge")
    y = np.pad(opened, ((0, n - size), (0, 0)), mode="edge")
    around = neighbors(y).reshape(-1, 3).astype(float)
    restored = np.asarray(ok_pair._grade(t, around, design=d, inverse=True)).reshape(n, 6, 3)
    _, f = trace(t, x, design=d)
    recovered, b = trace(t, y.astype(float), design=d, inverse=True)
    restored_delta = error(np.asarray(recovered)[:, None, :], restored)
    matrix = np.asarray(linear.ap1_matrix(t, d.linear_axes))
    baseline, cancellation = cones(exact)
    rounded, _ = cones(opened.astype(float))
    pairs = {name: (np.asarray(f[name]), np.asarray(b[name])) for name in ("linear", "enter", *d.order)}
    gaps = {name: error(*pair) for name, pair in pairs.items()}
    result = []
    for i in range(size):
        result.append(dict(cone=baseline[i].tolist(), stored_cone=rounded[i].tolist(),
                           relative_cone_min=float(cancellation[i].min()),
                           cone_sign_change=bool(np.any(np.sign(baseline[i]) != np.sign(rounded[i]))),
                           ulp_max=float(restored_delta[i].max()), ulp_errors=restored_delta[i].tolist(),
                           linear_condition=float(np.linalg.cond(matrix)),
                           stages={name: dict(forward=a[i].tolist(), backward=b[i].tolist(),
                                              error=float(gaps[name][i])) for name, (a, b) in pairs.items()}))
    return result


def traces32(d, count):
    """Keep compiled traces separate from the double precision index constants."""
    t = d.reset.astype(np.float32)
    source = np.empty((count, 3), np.float32)
    jax.clear_caches()
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*float64.*truncated to dtype float32.*", category=UserWarning)
        result = tuple(trace.lower(t, source, design=d, inverse=inv).compile() for inv in (False, True))
    jax.clear_caches()
    return result


def instrument(traces, theta, source, opened, indices):
    """Tracing can change XLA fusion. Keep the uninstrumented replay authoritative."""
    t = theta.astype(np.float32)
    output, f = traces[0](t, source)
    recovered, b = traces[1](t, opened)
    result = []
    for i in indices:
        row = {}
        for name in f:
            row[name] = dict(forward=np.asarray(f[name])[i].tolist(), backward=np.asarray(b[name])[i].tolist())
        result.append(dict(stages=row, opened_error=float(error(opened[i], np.asarray(output)[i])),
                           replay_error=float(error(source[i], np.asarray(recovered)[i]))))
    return result


def warp_gain(entered, warped):
    """Use each side's own pre-Warp chroma, unless reconstructing the untraced forward gain."""
    return float(np.linalg.norm(warped[1:]) / np.linalg.norm(entered[1:]))


def midpoint(args, fits, cases):
    """Ablate the Warp interpolation on the worst nonnegative source, with identical controls."""
    case = max((c for c in cases if min(c["source"]) >= 0.), key=lambda c: c["errors"]["full32"])
    row = next(r for r in fits if r["grade"] == case["grade"])
    scene, mass, _ = inputs(args, row["grade"])
    i = case["index"]
    stages = case["stages"]
    point = stages["enter"]["forward"]
    hue = float(np.rad2deg(np.arctan2(point[2], point[1])) % 360.)
    settings = row["controls"]
    cyan = 1. + settings["warp_radial_density_cyan"] / 100.
    blue = 1. + settings["warp_radial_density_blue"] / 100.
    center = np.sqrt(cyan * blue) * np.exp2(settings["warp_midpoint_density_cyan_blue"])
    result = dict(grade=row["grade"], index=i, hue=hue, cyan=cyan, blue=blue, knot=float(center),
                  expected=warp_gain(point, stages["X"]["forward"]),
                  inferred=warp_gain(point, stages["X"]["backward"]), designs={})
    for key in (KEY, "stable", study.CONTINUOUS):
        d = study.design(key)
        t = sh.parameters(d, settings).astype(np.float32)
        x = scene.astype(np.float32)
        forward, inverse, _ = ok_pair.compile_single(d, len(x))
        y = np.asarray(forward(t, x))
        recovered = np.asarray(inverse(t, y))
        e = error(x, recovered)
        instrumented = instrument(traces32(d, len(x)), t, x, y, [i])[0]
        traced = instrumented["stages"]
        result["designs"][key] = dict(opened=y[i].tolist(), restored=recovered[i].tolist(),
                                      forward_error=float(error(case["exact"], y[i])), inverse_error=float(e[i]),
                                      traced_gain=warp_gain(traced["enter"]["forward"], traced["X"]["forward"]),
                                      traced_opened_error=instrumented["opened_error"],
                                      chart=ok_pair.precision_stats(e, mass, (scene < 0.).any(axis=1)))
    return result


def probes(d, row, args, kernels, traces, expected):
    name = row["grade"]
    scene, mass, split = inputs(args, name)
    theta = sh.parameters(d, row["controls"])
    source, exact, opened, errors = replay(d, kernels, theta, scene)
    values = errors["full32"]
    mask = values > BOUND
    if expected["thresholds"]["0.01"]["count"] != mask.sum() or not np.isclose(
            values.max(), expected["maximum"], rtol=1.e-7, atol=1.e-12):
        raise ValueError(f"Study 005 inverse replay mismatch for {name}")
    peak = None
    if name in PEAKS:
        part, k = PEAKS[name]
        peak = k + (256**2 if part == "validation" else 0)
        if split[peak] != part or mass[peak] <= 0.:
            raise ValueError("Wrong chart index for response leverage color")
        mask[peak] = True
    mask[values.argmax()] = True
    indices = np.flatnonzero(mask)
    selected = inspect(d, theta, source[mask], exact[mask], opened[mask])
    traced = instrument(traces, theta, source, opened, indices)
    for detail, single, i in zip(selected, traced, indices, strict=True):
        detail.update(grade=name, index=int(i), local_index=int(i if i < 256**2 else i - 256**2),
                      split=str(split[i]), response_peak=bool(i == peak), weight=float(mass[i]),
                      source=source[i].tolist(), exact=exact[i].tolist(), opened=opened[i].tolist(),
                      errors={k: float(v[i]) for k, v in errors.items()}, instrumented32=single)
    return selected, errors, mass, split, (scene < 0.).any(axis=1)


def audit(args):
    data = run.read(args.decision)
    d = study.design(KEY)
    original = data["models"][KEY]
    fits = original["fits"]
    if (data["format"] != "jmh-toe-005-frozen-v1" or tuple(original["layout"]) != d.layout
            or len(fits) != 9 or {r["grade"] for r in fits} != sh.frozen()["inputs"].keys()):
        raise ValueError("Expected all nine frozen Toe Lift fits")
    kernels = ok_pair.compile_single(d, 256**2 + 512**2)
    traces = traces32(d, 256**2 + 512**2)
    details, masks, weights, signs, all_errors = [], [], [], [], {}
    for row in fits:
        expected = data["replay"]["grades"][row["grade"]]["inverse"][KEY]
        cases, errors, mass, split, signed = probes(d, row, args, kernels, traces, expected)
        weight = .25 if row["mode"] == "xyz" else 1. / 14.
        for case in cases:
            case["balanced_weight"] = weight * case["weight"]
        details.extend(cases)
        masks.append(split)
        weights.append(weight * mass)
        signs.append(signed)
        for key, values in errors.items():
            all_errors.setdefault(key, []).append(values)
    cases = sorted(details, key=lambda c: -c["errors"]["full32"])
    w, signed, parts = map(np.concatenate, (weights, signs, masks))
    totals, by_split = {}, {}
    for key, arrays in all_errors.items():
        values = np.concatenate(arrays)
        totals[key] = ok_pair.precision_stats(values, w, signed, breakdown=True)
        by_split[key] = {}
        for part in ("train", "holdout", "validation"):
            keep = parts == part
            by_split[key][part] = ok_pair.precision_stats(values[keep], w[keep], signed[keep])
    return dict(decision_sha256=sha256(args.decision.read_bytes()).hexdigest(), cases=cases,
                totals=totals, splits=by_split, midpoint=midpoint(args, fits, cases))


def summary(data):
    lines = ["# Toe Lift 36 J · AP1 precision", "",
             "All paths use the same rounded controls and source. Output stays disabled. "
             "Each row includes zero-weight colors in its count and worst error. "
             "Photographic statistics use the original balanced weights.", "",
             "| Forward | AP1 storage | Inverse | Worst | Photo p99.9 | Count >0.01 | Photo fraction >0.01 |",
             "|---|---|---|---:|---:|---:|---:|"]
    for key, bits in (("rounded64", "64 | 64 | 64"), ("cast", "64 | 32 | 64"), ("forward32", "32 | 32 | 64"),
                      ("inverse32", "64 | 32 | 32"), ("full32", "32 | 32 | 32")):
        row = data["totals"][key]
        tail = row["thresholds"]["0.01"]
        lines.append(f"| {bits} | {row['maximum']:.5g} | {row['photo_p999']:.5g} "
                     f"| {tail['count']} | {tail['photo_fraction']:.5g} |")
    m = data["midpoint"]
    lines.extend(["", "## Cyan to blue midpoint", "",
                  f"{m['grade']} chart index {m['index']} has hue {m['hue']:.6f}°. "
                  f"The double-precision Warp gain is {m['expected']:.7f}. "
                  f"Reversing the stored float32 output to just after Warp implies {m['inferred']:.7f}. "
                  f"The blue endpoint gain is {m['blue']:.7f}.", "",
                  "| Variant | Forward error | Round trip | Traced gain | Trace effect on output |",
                  "|---|---:|---:|---:|---:|"])
    for key, row in m["designs"].items():
        lines.append(f"| {key} | {row['forward_error']:.5g} | {row['inverse_error']:.5g} "
                     f"| {row['traced_gain']:.7f} | {row['traced_opened_error']:.5g} |")
    lines.extend(["", "Tracing stages can change floating-point evaluation. The main measurements use "
                  "the original uninstrumented kernels. The JSON includes each stage and all six "
                  "single-channel one-ULP neighbors of every reported stored color.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "chart", "validation", "primary-grades", "validation-grades", "profile", "decision"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text(summary(result))
