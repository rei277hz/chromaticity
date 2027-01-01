"""Study 006. Finite control independence and separate native-pixel inverse scans."""
import argparse
from functools import partial
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(18, 18, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[parser.parse_known_args()[0].lane % len(lanes)])

import jax
import numpy as np
from PIL import Image

from . import alt_order_run as run, b26_opendrt, jmh_duo_probe as probe, jmh_probes as probes
from . import jmh_scenes as scenes, jmh_shadow as sh, jmh_six_model as model
from . import jmh_trio_scenes as trio, jmh_trio_study as study, ok_pair

BASE = "toe-lift-36"
# The two high-leverage Toe looks, then the worst signed and positive inverse looks.
RISK = ("ev0-rgc-5219-ev0-rgc-2383fix", "ev0-2383fix",
        "ev0-rgc-8547-ev0-rgc-2383fix", "evm2-rgc-8547-evp2-rgc-2383fix")
SIDE = 256
BLOCK = SIDE**2
SPACES = ("display", "ap1")


def gram(delta):
    """One frame has unit mass independent of its resolution and padding."""
    rows = np.asarray(delta)
    if rows.shape[0] != 4 or rows.shape[2] != 3 or not rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError("Expected four finite nonempty control responses")
    flat = rows.reshape(4, -1)
    return flat @ flat.T / rows.shape[1]


def finite(d, row, scene, display):
    """Compare matched finite Black/Toe moves with local Midtones directions."""
    content = np.any(scene != 0., axis=1)

    def render(theta):
        linear, output = scenes._project(d, theta, scene, display)
        opened = ok_pair._grade(theta, scene, design=d) if display else output
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite display input")
        return np.stack((scenes._lab(linear), opened))[:, content]

    original = render(sh.parameters(d, row["controls"]))
    points, steps = probes._perturb(d, row["controls"], probe.PHYSICAL[2:])
    mid = [(render(hi) - render(lo)) / step for lo, hi, step in zip(points[::2], points[1::2], steps, strict=True)]
    moves = {}
    for edit in row["edits"]:
        axis, sign, size = edit["control"], edit["direction"], edit["size"]
        key = axis, sign, size
        if (key in moves or axis not in probe.AXES or sign not in (-1, 1) or size not in (1, 2)
                or not edit["amount"] > 0.):
            raise ValueError("Invalid finite shadow edit")
        moves[key] = (render(sh.parameters(d, edit["controls"])) - original) / (sign * edit["amount"])
    pairs = {}
    for sign in (-1, 1):
        for size in (1, 2):
            if all((axis, sign, size) in moves for axis in probe.AXES):
                rows = [moves[axis, sign, size] for axis in probe.AXES] + mid
                pairs[f"{sign:+d}:{size}"] = {space: gram([r[i] for r in rows]).tolist()
                                             for i, space in enumerate(SPACES)}
    return pairs


def pooled(frames, space):
    """Pool energy before projection. Keep individual matched-step results for inspection."""
    if not frames or any(frame.keys() != frames[0].keys() for frame in frames):
        raise ValueError("Unmatched look sets")
    looks = {}
    for name in frames[0]:
        edits = frames[0][name]
        if any(f[name].keys() != edits.keys() for f in frames):
            raise ValueError("Inconsistent matched steps")
        if not edits:
            raise ValueError(f"No matched edits for {name}")
        steps = {key: np.mean([frame[name][key][space] for frame in frames], axis=0) for key in edits}
        combined = probe.response(np.mean(list(steps.values()), axis=0))
        looks[name] = dict(combined, steps={k: probe.response(v) for k, v in steps.items()})
    return dict(looks=looks, summary=study.aggregate(list(looks.values())),
                matched=sum(len(v["steps"]) for v in looks.values()))


def _peak(part, values, offset, width):
    i = int(np.argmax(values))
    y, x = divmod(offset + i, width)
    return dict(maximum=float(values[i]), x=x, y=y, source=part[i].tolist())


def _roundtrip(kernels, theta, scene):
    # AP1 storage has to be materialized before starting the inverse.
    forward, inverse = kernels
    opened = np.asarray(forward(theta, scene))
    restored = np.asarray(inverse(theta, opened))
    if any(a.dtype != scene.dtype or not np.isfinite(a).all() for a in (opened, restored)):
        raise ValueError("Invalid materialized open Grade")
    source = scene.astype(float, copy=False)
    error = np.max(np.abs(restored - source) / (1. + np.abs(source)), axis=1)
    return opened, restored, error


def scan(scene, kernels, theta, double, lifted=None):
    """One unedited look, all native pixels, including exact zeros and out-of-gamut samples."""
    dtype = np.float64 if double else np.float32
    theta = theta.astype(dtype)
    rgb = scene.reshape(-1, 3)
    thresholds = (2.e-8,) if double else ok_pair._THRESHOLDS
    counts = {f"{v:g}": 0 for v in thresholds}
    signed = counts.copy()
    worst = toe_peak = None
    power = 0.
    for offset in range(0, len(rgb), BLOCK):
        part = rgb[offset:offset + BLOCK]
        block = np.pad(part, ((0, BLOCK - len(part)), (0, 0)), mode="edge").astype(dtype, copy=False)
        opened, restored, errors = _roundtrip(kernels, theta, block)
        errors = errors[:len(part)]
        negative = np.any(part < 0., axis=1)
        for limit in thresholds:
            above = errors > limit
            counts[f"{limit:g}"] += int(above.sum())
            signed[f"{limit:g}"] += int((above & negative).sum())
        if worst is None or errors.max() > worst["maximum"]:
            i = int(errors.argmax())
            worst = dict(_peak(part, errors, offset, scene.shape[1]),
                         opened=opened[i].tolist(), recovered=restored[i].tolist())
        if lifted is not None:
            change = np.asarray(kernels[0](lifted, block))[:len(part)] - opened[:len(part)]
            energy = np.sum(change**2, axis=1)
            if not np.isfinite(energy).all():
                raise ValueError("Nonfinite finite Toe response")
            power += float(energy.sum())
            if toe_peak is None or energy.max() > toe_peak["maximum"]:
                toe_peak = _peak(part, energy, offset, scene.shape[1])
    if toe_peak is not None:
        toe_peak.update(total=power, fraction=toe_peak["maximum"] / power if power else None)
    return dict(samples=len(rgb), thresholds=counts, signed=signed, worst=worst, toe=toe_peak)


@jax.jit
def _display(scene):
    linear = b26_opendrt.display_linear(scene)
    return linear, scenes._lab(linear)


def crop(scene, peak, path, icc, render):
    """Save native before, after, and 8× absolute sRGB difference as a single lossless image."""
    h, w = scene.shape[:2]
    x = max(0, min(peak["x"] - SIDE // 2, w - SIDE))
    y = max(0, min(peak["y"] - SIDE // 2, h - SIDE))
    pixels = scene[y:y + SIDE, x:x + SIDE].reshape(BLOCK, 3)
    (before, lab0), (after, lab1) = render(pixels)
    delta = np.linalg.norm(np.asarray(lab1) - lab0, axis=-1).reshape(SIDE, SIDE)
    linear = np.asarray([before, after]).reshape(2, SIDE, SIDE, 3)
    if not np.isfinite(linear).all() or not np.isfinite(delta).all():
        raise ValueError("Nonfinite diagnostic display")
    first, second = scenes._srgb(linear)
    sheet = np.concatenate((first, second, np.minimum(1., scenes.GAIN * np.abs(first - second))), axis=1)
    Image.fromarray(np.rint(255. * sheet).astype(np.uint8)).save(path, icc_profile=icc)
    return dict(file=path.name, sha256=scenes.digest(path), x=x, y=y,
                delta=float(delta[peak["y"] - y, peak["x"] - x]), maximum=float(delta.max()),
                visible=int((delta >= .01).sum()))


def native(scene, d, looks, output, icc):
    kernels = ok_pair.compile_single(d, BLOCK)[:2]
    jax.clear_caches()
    wide = tuple(partial(ok_pair._grade, design=d, inverse=inv) for inv in (False, True))
    results = {}
    for name in RISK:
        row = looks[name]
        theta = sh.parameters(d, row["controls"])
        lifted = None
        if name in RISK[:2]:
            lift = [e for e in row["edits"] if (e["control"], e["direction"], e["size"]) == ("brightness", 1, 2)]
            if lift:
                lifted = sh.parameters(d, lift[0]["controls"])
        single = scan(scene, kernels, theta, False)
        double = scan(scene, wide, theta, True, lifted)
        results[name] = dict(float32=single, float64=double)

        def inverse_view(pixels):
            source = pixels.astype(np.float32)
            restored = _roundtrip(kernels, theta.astype(np.float32), source)[1]
            return _display(source.astype(float)), _display(restored.astype(float))

        peak = single["worst"]
        peak["crop"] = crop(scene, peak, output / f"{d.key}-{name}-inverse.png", icc, inverse_view)
        if lifted is not None:
            def grade_view(pixels):
                return [_display(ok_pair._grade(t, pixels, design=d, display=True)) for t in (theta, lifted)]

            peak = double["toe"]
            peak["crop"] = crop(scene, peak, output / f"{d.key}-{name}-toe.png", icc, grade_view)
    return results


def worker(args, decision, keys, digest):
    path, checksum, cohort = args.frame
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    scene = trio.load(path, checksum, cohort)
    sampled = scenes.sample(scene).reshape(-1, 3)
    modes = {"mixed": True, "reset": False, **{r["grade"]: r["mode"] == "aces" for r in sh.frozen()["model"]["fits"]}}
    models = {}
    for key in keys:
        d = model.design(key)
        looks = decision["models"][key]["probe"]["looks"]
        if set(looks) != set(modes):
            raise ValueError("Unexpected look set")
        moves = {k: finite(d, row, sampled, modes[k]) for k, row in looks.items()}
        models[key] = dict(moves=moves, safety=native(scene, d, looks, out, icc))
    return dict(source=Path(path).name, sha256=checksum, decision_sha256=digest, models=models,
                samples=len(sampled), content=int(np.any(sampled != 0., axis=1).sum()),
                signed=int(np.any(scene < 0., axis=-1).sum()), pixels=int(np.prod(scene.shape[:2])))


def _copy(peak, folders, dest):
    item = peak["crop"]
    name = item["file"]
    if Path(name).name != name:
        raise ValueError("Unexpected diagnostic path")
    source = folders[peak["frame"]] / name
    if scenes.digest(source) != item["sha256"]:
        raise ValueError("Changed diagnostic crop")
    copyfile(source, dest / name)
    return dict(peak, crop=dict(item, file="crops/" + name))


def safety(records, folders, dest):
    total = {}
    for precision in ("float32", "float64"):
        looks = {}
        for name in RISK:
            rows = {frame: rec[name][precision] for frame, rec in records.items()}
            value = max(rows, key=lambda k: rows[k]["worst"]["maximum"])
            worst = dict(rows[value]["worst"], frame=value)
            if precision == "float32":
                worst = _copy(worst, folders, dest)
            peak = None
            if any(r["toe"] for r in rows.values()):
                selected = max(rows, key=lambda k: rows[k]["toe"]["maximum"])
                peak = _copy(dict(rows[selected]["toe"], frame=selected), folders, dest)
            counts = {field: {k: sum(r[field][k] for r in rows.values()) for k in rows[value][field]}
                      for field in ("thresholds", "signed")}
            looks[name] = dict(samples=sum(r["samples"] for r in rows.values()), maximum=worst["maximum"],
                               worst=worst, toe=peak, **counts)
        counts = {field: {k: sum(r[field][k] for r in looks.values()) for k in looks[RISK[0]][field]}
                  for field in ("thresholds", "signed")}
        total[precision] = dict(looks=looks, maximum=max(v["maximum"] for v in looks.values()),
                                samples=sum(v["samples"] for v in looks.values()), **counts)
    return total


def reduce(parts, digest, keys, output):
    rows, folders = {}, {}
    for path in parts:
        folder = path if path.is_dir() else path.parent
        row = run.read(folder / "result.json")
        name = row["source"]
        if (row["decision_sha256"] != digest or set(row["models"]) != set(keys)
                or name in rows or row["samples"] != scenes.GRID**2):
            raise ValueError("Inconsistent or duplicate scene evidence")
        rows[name], folders[name] = row, folder
    if set(rows) != scenes.reserved():
        raise ValueError("Incomplete set of reserve frames")
    crops = output / "crops"
    crops.mkdir(exist_ok=True, parents=True)
    models = {}
    for key in keys:
        frames = {name: row["models"][key] for name, row in sorted(rows.items())}
        display, ap1 = [pooled([f["moves"] for f in frames.values()], space) for space in SPACES]
        risks = safety({name: f["safety"] for name, f in frames.items()}, folders, crops)
        failures = study.gates(display["summary"])
        if risks["float64"]["maximum"] > 2.e-8:
            failures.append("native float64 inverse")
        models[key] = dict(**display, ap1=ap1, safety=risks, failures=failures)
    return dict(decision_sha256=digest, models=models, samples=sum(v["samples"] for v in rows.values()),
                pixels=sum(v["pixels"] for v in rows.values()),
                frames={name: {k: v for k, v in row.items() if k not in ("models", "decision_sha256")}
                        for name, row in rows.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("decision", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--color", type=Path)
    p.add_argument("--frame", nargs=3)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--part", type=Path, action="append")
    p.add_argument("--model")
    p.add_argument("--variants-only", action="store_true")
    args = p.parse_args()
    decision = run.read(args.decision)
    digest = scenes.digest(args.decision)
    keys = ([] if args.variants_only else [BASE]) + decision.get("variants", [])
    if args.model:
        keys = [args.model]
    result = worker(args, decision, keys, digest) if args.frame else reduce(args.part, digest, keys, args.output_dir)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
