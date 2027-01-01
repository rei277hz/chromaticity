"""Screen matched JMh Toe edits on reserve frames and render selected full-size pairs."""
import argparse
from itertools import combinations
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(15, 15, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[(9 + early.parse_known_args()[0].lane) % len(lanes)])

import numpy as np
from PIL import Image

from . import alt_order_run as run, b20_render, b20_short, b21_render, linear
from . import jmh_controls as mc, jmh_scenes as scenes, jmh_shadow as sh


FORMAT = "jmh-control-scenes-v1"
STRENGTHS = (.25, .5)
BRIGHTNESS = .05
METHOD = (scenes.METHOD + " Positive Toe reduces the slope at black. Both steps are in stops of that "
          "slope, with Brightness held constant. Brightness edits use 5% of the legal range at the "
          "starting Toe. Candidates are screened provisionally on the full-frame preview. Review "
          "eligibility is measured again on full-resolution sRGB JPEGs.")


def _point(values, pair):
    low, contrast = pair
    return sh.parameters(sh.design("current"), values | {sh.LOW: low, "shadow_contrast": contrast})


def changes(key, values):
    """Skip blocked directions without reducing the requested adjustment."""
    for sign in (-1, 1):
        for size in STRENGTHS:
            try:
                pair = mc.matched(key, values, sign * size)
            except ValueError:
                continue
            yield "Toe", sign * size, _point(values, pair)
    b, t = mc.encode(key, values)
    (low, high), _ = mc.limits(key, values)
    for step in (-BRIGHTNESS, BRIGHTNESS):
        target = b + step * (high - low)
        if low <= target <= high:
            yield "Brightness", step, _point(values, mc.decode(key, values, target, t))


def probes(keys):
    d = sh.design("current")
    for key in keys:
        for look, display, values in scenes.settings(d, sh.frozen()["model"]):
            theta = sh.parameters(d, values)
            first = float(sh.curve(d, theta)[0][1])
            yield d, look, display, theta, first, list(changes(key, values))


def _contrasts(index, keys):
    for i, (look, _, _) in enumerate(scenes.LOOKS):
        for j, (left, right) in enumerate(combinations(keys, 2)):
            for sign in (-1, 1):
                name = f"f{index}-l{i}-p{j}-" + ("plus" if sign > 0 else "minus")
                yield dict(id=name, look=look, left=left, right=right, direction=sign)


def _preview(path):
    # The upper middle cell is the edited full frame. The lower row is a detail crop.
    with Image.open(path) as sheet:
        return b20_short.oklab(sheet.crop((sheet.width // 3, 0, 2 * sheet.width // 3, sheet.height // 2)))


def _visibility(left, right, width):
    """Estimate the review's 64-pixel local window in the downsampled preview."""
    changed = np.linalg.norm(left - right, axis=-1) >= b20_short.DISTANCE
    n = max(1, round(b21_render.LOCAL_TILE * b20_short.BLOCK * changed.shape[1] / width))
    sums = np.pad(changed, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    tiles = sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]
    return float(changed.mean()), float(tiles.max(initial=0)) / n**2


def _evidence(frame, local):
    return dict(frame=frame, local=local,
                evident=frame >= b20_short.MIN_FRACTION or local >= b21_render.LOCAL_FRACTION)


def first_pass(description, keys, plans, output, icc):
    item = scenes.frame(description, output, plans, icc)
    previews = {}
    # All mappings ultimately render the same 'current' JMh evaluator.
    for row, key in zip(item["rows"], (k for k in keys for _ in scenes.LOOKS), strict=True):
        row["model"] = key
        edits = {e["delta"]: e["preview"] for e in row["edits"] if e["control"] == "Toe"}
        for sign in (-1, 1):
            if all(sign * size in edits for size in STRENGTHS):
                previews[row["look"], key, sign] = _preview(output / edits[sign * max(STRENGTHS)])
    item["candidates"] = []
    for pair in _contrasts(description[0], keys):
        a, b = [previews.get((pair["look"], pair[side], pair["direction"])) for side in ("left", "right")]
        if a is not None and b is not None:
            evidence = _evidence(*_visibility(a, b, item["width"]))
            item["candidates"].append(dict(pair, source=item["source"], **evidence))
    return item


def _jpeg(path, scene, theta, display, icc):
    """Evaluate every pixel in bounded blocks, preserving signed AP1 until the display."""
    d = sh.design("current")
    flat = scene.reshape(-1, 3)
    pixels = np.empty(flat.shape, np.uint8)
    n = 65536
    for start in range(0, len(flat), n):
        block = flat[start:start + n]
        padded = np.pad(block, ((0, n - len(block)), (0, 0)), mode="edge")
        rgb, ap1 = scenes._project(d, theta, padded, display)
        rgb = np.asarray(rgb)[:len(block)]
        if not np.isfinite(rgb).all() or not np.isfinite(np.asarray(ap1)[:len(block)]).all():
            raise ValueError(f"Nonfinite full-frame JMh render in {path.name}")
        pixels[start:start + n] = np.rint(255. * scenes._srgb(rgb)).astype(np.uint8)
    Image.fromarray(pixels.reshape(scene.shape)).save(
        path, format="JPEG", quality=100, subsampling=0, progressive=False, icc_profile=icc)


def _reduced(path):
    with Image.open(path) as jpeg:
        return b20_short.oklab(jpeg.reduce(b20_short.BLOCK))


def replay(description, keys, selection, output, icc):
    index, path, checksum, cohort, _ = description
    path = Path(path)
    rows = [r for r in selection if r["source"] == path.name]
    if not rows:
        return []
    if path.name not in scenes.reserved() or scenes.digest(path) != checksum:
        raise ValueError(f"Unexpected reserve EXR {path.name}")
    pairs = {p["id"]: p for p in _contrasts(index, keys)}
    for row in rows:
        pair = pairs.get(row["id"])
        if pair is None or any(row[k] != v for k, v in pair.items()):
            raise ValueError("Selected candidate differs from the frozen designs")
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    scene = b20_render.read_xyz(path, matrix) @ linear.XYZ_D65_TO_AP1.T
    d = sh.design("current")
    looks = {name: (display, values) for name, display, values in scenes.settings(d, sh.frozen()["model"])}
    files = {}

    def render(look, key=None, step=None):
        token = (look, key, step)
        if token not in files:
            display, values = looks[look]
            theta = (sh.parameters(d, values) if key is None else
                     _point(values, mc.matched(key, values, step)))
            filename = f"f{index}-{len(files)}.jpg"
            _jpeg(output / filename, scene, theta, display, icc)
            files[token] = filename
        return files[token]

    result = []
    for row in rows:
        images = {"original": render(row["look"])}
        for side in ("left", "right"):
            for i, size in enumerate(STRENGTHS, 1):
                images[side + str(i)] = render(row["look"], row[side], row["direction"] * size)
        a, b = (_reduced(output / images[side]) for side in ("left2", "right2"))
        result.append(dict(row, images=images, **_evidence(*b21_render.visibility(a, b))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", type=Path)
    parser.add_argument("--lane", type=int)
    parser.add_argument("--selection", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--frame", nargs=5, action="append")
    action.add_argument("--shard", type=Path, action="append")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    decision = run.read(args.decision)
    keys = ("current", decision["fixed"], decision["coupled"])
    if tuple(map(mc.family, keys)) != ("current", "fixed", "coupled"):
        raise ValueError("Expected the reference and the two control finalists")
    models = [dict(id=k, name=mc.label(k)) for k in keys]
    meta = scenes.header(dict(models=models, selected=None), scenes.digest(args.decision))
    meta.update(format=FORMAT, fixed=keys[1], coupled=keys[2], method=METHOD)
    if args.frame:
        run.pin(0, 1)
        icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    if args.selection:
        if not args.frame:
            parser.error("--selection requires --frame")
        candidates = run.read(args.selection)["candidates"]
        rows = [r for f in args.frame for r in replay(f, keys, candidates, output, icc)]
        run.save(output, dict(candidates=rows), "replay.json")
        return
    (output / "scenes").mkdir(exist_ok=True)
    if args.frame:
        plans = list(probes(keys))
        frames = [first_pass(f, keys, plans, output, icc) for f in args.frame]
    else:
        frames = scenes.merge(args.shard, meta, output)
        meta["candidates"] = [c for item in frames for c in item.pop("candidates")]
    run.save(output, dict(meta, frames=frames), "scenes.json")


if __name__ == "__main__":
    main()
