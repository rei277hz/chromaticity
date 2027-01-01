"""Replay individual shadow edits on photographs held outside the fitting profile."""
import argparse
from functools import partial
from hashlib import file_digest
import os
from pathlib import Path
from shutil import copyfile
from typing import NamedTuple

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(15, 15, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[(9 + early.parse_known_args()[0].lane) % len(lanes)])

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from . import alt_order_run as run, b20_render, b21_render, b22_weights, b26_opendrt
from . import jmh_shadow as sh, linear, ok_space


FORMAT = "jmh-shadow-scenes-v1"
LOOKS = (("reset", "Reset", "xyz"), ("mixed", "Mixed grade", "aces"),
         ("ev0-rgc-5219", "Open 5219", "xyz"), ("ev0-rgc-8547", "Open 8547", "xyz"),
         ("evm2-rgc-5219-evp2-rgc-2383fix", "−2 EV 5219 / +2 EV 2383", "aces"))
GRID = 128
THUMB = 224
GAIN = 8
METHOD = ("The 18 reserve frames have no paired targets and did not contribute to photographic weights. "
          "Each measurement uses one original pixel per cell of a 128 × 128 stratified grid, with the same "
          "sample and source exposure for every model. Coverage and response refer to the full frame. "
          "Each edit starts from the indicated settings. Infeasible directions are omitted. "
          "Mixed and print looks include their AP1 Output. Every preview uses OpenDRT v1.1.0 Standard. "
          "The preview averages scene-linear inputs before grading. The crop favors textured shadows "
          "in the ungraded frame.")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def reserved():
    manifest = b22_weights.corpus()
    frames = {name for name, why in manifest["excluded"].items() if why == "B21 confirmation reserve"}
    if len(frames) != 18 or frames.intersection(manifest["frames"]):
        raise ValueError("Expected 18 distinct scenes outside the training profile")
    return frames


def sample(xyz):
    """Stratify in continuous image coordinates, preserving signed full-resolution pixel values."""
    h, w = xyz.shape[:2]
    if min(h, w) < GRID:
        raise ValueError("Source frame too small for the sampling grid")
    dy, dx = np.random.default_rng(20261230).random((2, GRID, GRID))
    y = ((np.arange(GRID)[:, None] + dy) * (h / GRID)).astype(int)
    x = ((np.arange(GRID)[None, :] + dx) * (w / GRID)).astype(int)
    return xyz[y, x]


def shadow_crop(luma, width, height):
    """Choose one quarter-width, quarter-height source window without looking at any grade."""
    size = GRID // 4
    ev = np.log2(np.clip(luma, 2.**-12, 2.**-4))
    shadow = (luma >= 2.**-12) & (luma <= 2.**-4)

    def tiles(values):
        total = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (total[size:, size:] - total[:-size, size:] -
                total[size:, :-size] + total[:-size, :-size]) / size**2

    # Favor dark detail over letterbox black, uniform sky or featureless black fabric.
    share = tiles(shadow)
    mass = np.where(share > 0., share, 1.)
    spread = np.maximum(tiles(shadow * ev**2) / mass - (tiles(shadow * ev) / mass)**2, 0.)**.5
    score = share * (1. + np.minimum(spread, 2.))
    if not score.any():
        return [3 * width // 8, 3 * height // 8, width // 4, height // 4]
    y, x = np.unravel_index(score.argmax(), score.shape)
    return [int(x) * width // GRID, int(y) * height // GRID, width // 4, height // 4]


def _thumbnail(image, size):
    channels = [Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.BOX)
                for channel in np.moveaxis(image, 2, 0)]
    return np.stack(channels, axis=-1).reshape(-1, 3)


def inputs(xyz):
    h, w = xyz.shape[:2]
    pixels = sample(xyz)
    crop = shadow_crop(pixels[..., 1], w, h)
    x, y, cw, ch = crop
    size = (round(THUMB * w / max(w, h)), round(THUMB * h / max(w, h)))
    images = (_thumbnail(xyz, size), _thumbnail(xyz[y:y + ch, x:x + cw], size))
    # Keep samples first. Neither the crop nor the area-filtered thumbnails enter the statistics.
    scene = np.concatenate((pixels.reshape(-1, 3), *images)) @ linear.XYZ_D65_TO_AP1.T
    return scene, size, crop


def settings(d, model):
    fits = {row["grade"]: row for row in model["fits"]}
    for look, _, mode in LOOKS:
        if look == "reset":
            values = {}
        elif look == "mixed":
            values = sh.mixed(d)
        else:
            row = fits[look]
            values = row["controls"]
            if row["mode"] != mode or set(values) != set(d.names_for(mode)):
                raise ValueError(f"Unmatched scene controls for {model['id']} / {look}")
        yield look, mode == "aces", values


def changes(d, controls):
    """Change one slider at a time. Never substitute a different step at a limit."""
    controls_to_try = [("shadow_contrast", .5), (sh.LOW, .5), (sh.DEPTH, .5)]
    controls_to_try.extend((name, 2.) for name in (*sh.SHADOWS, *sh.LOW_TINT))
    for name, amount in controls_to_try:
        if name not in d.limits:
            continue
        lo, hi = d.limits[name]
        for delta in (amount, -amount):
            value = controls.get(name, sh.DEFAULTS[name]) + delta
            if not lo <= value <= hi:
                continue
            try:
                theta = sh.parameters(d, controls | {name: value})
            except ValueError:
                # The input may also hit the coupled minimum Tone gap.
                if name != sh.LOW:
                    raise
                continue
            yield name, delta, theta


def coverage(input_j, black, scene, d, first):
    """Count both signs in the same native intervals the stages evaluate."""
    h = np.abs(black)
    low = d.layout[4]
    shadow = d.layout[3] if d.tint != "merged" else None
    if not np.isfinite([input_j, black]).all():
        raise ValueError("Nonfinite JMh trace")
    return dict(below_tone=float(np.mean(np.abs(input_j) <= first)) if first is not None else None,
                below_tint=float(np.mean(h <= shadow)) if shadow is not None else None,
                below_low=float(np.mean(h <= low)), signed=float(np.mean(np.any(scene < 0., axis=1))),
                negative_j=float(np.mean(black < 0.)), negative_linear_j=float(np.mean(input_j < 0.)),
                tone_j=first, tint_j=shadow, low_j=low)


def response(before, after, shadows):
    """Separate reach in open AP1 from the displayed effect including any Output."""
    distance = 100. * np.linalg.norm(after.lab - before.lab, axis=1)
    magnitude = np.linalg.norm(after.opened - before.opened, axis=1)
    peak = np.quantile(magnitude, .99, method="inverted_cdf")
    reach = None
    if np.any(shadows):
        # A change below roundoff in most pixels should not masquerade as broad reach.
        reach = float(np.mean(magnitude[shadows] >= .1 * peak)) if peak > 1.e-12 else 0.
    return dict(rms=float(np.mean(distance**2)**.5), p95=float(np.quantile(distance, .95)),
                changed=float(np.mean(distance >= 1.)), reach=reach)


def _srgb(linear_rgb):
    # The OpenDRT evaluator returns linear Rec.709, before any 2.4 encoding.
    return np.where(linear_rgb <= .0031308, 12.92 * linear_rgb, 1.055 * linear_rgb**(1. / 2.4) - .055)


def sheet(path, before, after, icc):
    delta = np.minimum(1., GAIN * np.abs(after - before))
    data = np.concatenate((before, after, delta), axis=1)
    Image.fromarray(np.rint(255. * data).astype(np.uint8)).save(
        path, format="JPEG", quality=92, subsampling=0, icc_profile=icc)


@partial(jax.jit, static_argnames=("d",))
def _trace(d, theta, scene):
    values = sh.trace(d, theta, scene)
    return tuple(values[k][:, 0] for k in ("input", "black"))


@partial(jax.jit, static_argnames=("d", "display"))
def _project(d, theta, scene, display):
    ap1 = sh.grade(theta, scene, design=d, display=display)
    return b26_opendrt.display_linear(ap1), ap1


def probes(model):
    d = sh.design(model["id"])
    for look, display, values in settings(d, model):
        theta = sh.parameters(d, values)
        source = sh.curve(d, theta)[0]
        first = float(source[1]) if len(source) == 5 else None
        yield (d, look, display, theta, first, list(changes(d, values)))


@jax.jit
def _lab(rgb):
    return ok_space.coordinates(rgb @ linear.REC709_TO_XYZ_D65.T, "oklch")


class View(NamedTuple):
    lab: np.ndarray
    opened: np.ndarray
    image: np.ndarray


def measure(scene, size, probe, output, prefix, icc):
    d, look, display, theta, first, edits = probe
    n = GRID**2
    blocks = np.pad(scene, ((0, -len(scene) % n), (0, 0))).reshape(-1, n, 3)
    y = scene[:n] @ linear.AP1_TO_XYZ_D65[1]
    shadows = np.all(scene[:n] >= 0., axis=1) & (y >= 2.**-10) & (y <= 2.**-3)

    def render(point):
        parts = [_project(d, point, block, display) for block in blocks]
        pixels = np.concatenate([np.asarray(rgb) for rgb, _ in parts])[:len(scene)]
        opened = np.asarray(_project(d, point, blocks[0], False)[1] if display else parts[0][1])
        if (not np.isfinite(pixels).all() or not np.isfinite(opened).all()
                or any(not np.isfinite(ap1).all() for _, ap1 in parts)):
            raise ValueError(f"Nonfinite scene output in {d.key} / {look}")
        image = _srgb(pixels[n:]).reshape(2 * size[1], size[0], 3)
        return View(np.asarray(_lab(pixels[:n])), opened, image)

    lights = [np.asarray(j) for j in _trace(d, theta, scene[:n])]
    spans = coverage(*lights, scene[:n], d, first)
    spans["shadow_samples"] = int(shadows.sum())
    before = render(theta)
    results = []
    for i, (name, delta, edited) in enumerate(edits):
        after = render(edited)
        filename = f"scenes/{prefix}-{i}.jpg"
        sheet(output / filename, before.image, after.image, icc)
        results.append(dict(control=name, delta=delta, preview=filename, **response(before, after, shadows)))
    return dict(model=d.key, look=look, coverage=spans, edits=results)


def frame(description, output, plans, icc):
    index, path, checksum, cohort, title = description
    path = Path(path)
    if path.name not in reserved() or digest(path) != checksum:
        raise ValueError(f"Unexpected reserve EXR {path.name}")
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    xyz = b20_render.read_xyz(path, matrix)
    h, w = xyz.shape[:2]
    scene, size, crop = inputs(xyz)
    del xyz
    identifier = "frame-" + str(index)
    rows = [measure(scene, size, probe, output, f"{identifier}-{i}", icc) for i, probe in enumerate(plans)]
    return dict(id=identifier, title=title, source=path.name, cohort=cohort, sha256=checksum, samples=GRID**2,
                width=w, height=h, crop=crop, rows=rows)


def header(decision, fingerprint):
    models = [dict(id=m["id"], name=m["name"]) for m in decision["models"]]
    keys = {m["id"] for m in models}
    chosen = decision["selected"]
    if len(keys) != len(models) or "current" not in keys or chosen is not None and chosen not in keys:
        raise ValueError("Invalid shadow decision models")
    return dict(format=FORMAT, decision_sha256=fingerprint, selected=chosen, models=models,
                looks=[dict(id=k, name=label) for k, label, _ in LOOKS], method=METHOD)


def merge(parts, metadata, output):
    expected = [(m["id"], k["id"]) for m in metadata["models"] for k in metadata["looks"]]
    frames = []
    for directory in parts:
        data = run.read(directory / "scenes.json")
        rows = data.pop("frames")
        if data != metadata:
            raise ValueError("Mismatched scene decision")
        for item in rows:
            if ([(r["model"], r["look"]) for r in item["rows"]] != expected
                    or any(not r["edits"] for r in item["rows"])):
                raise ValueError("Incomplete panel of scene edits")
            frames.append(item)
    if (len(frames) != 18 or len({item["id"] for item in frames}) != len(frames)
            or {item["source"] for item in frames} != reserved()):
        raise ValueError("Incomplete reserve scene set")
    for directory in parts:
        for path in (directory / "scenes").glob("*.jpg"):
            target = output / "scenes" / path.name
            if target.exists():
                raise ValueError("Duplicate preview")
            copyfile(path, target)
    expected_files = [edit["preview"] for item in frames for r in item["rows"] for edit in r["edits"]]
    assets = {str(p.relative_to(output)) for p in (output / "scenes").glob("*.jpg")}
    if len(expected_files) != len(assets) or set(expected_files) != assets:
        raise ValueError("Missing or repeated scene preview")
    return sorted(frames, key=lambda item: int(item["id"].split("-")[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", type=Path)
    parser.add_argument("--lane", type=int)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--frame", nargs=5, action="append")
    action.add_argument("--shard", type=Path, action="append")
    args = parser.parse_args()
    output = args.output_dir
    (output / "scenes").mkdir(parents=True, exist_ok=True)
    decision = run.read(args.decision)
    metadata = header(decision, digest(args.decision))
    if args.frame:
        run.pin(0, 1)
        icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
        plans = [plan for model in decision["models"] for plan in probes(model)]
        frames = [frame(row, output, plans, icc) for row in args.frame]
    else:
        frames = merge(args.shard, metadata, output)
    run.save(output, dict(metadata, frames=frames), "scenes.json")


if __name__ == "__main__":
    main()

