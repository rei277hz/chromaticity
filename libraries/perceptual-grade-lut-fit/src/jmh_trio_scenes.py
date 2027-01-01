"""Full-frame comparisons and separate scene-linear thumbnails for JMh shadows."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(18, 18, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[(9 + early.parse_known_args()[0].lane) % len(lanes)])

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from . import alt_order_run as run, b20_render, b20_short, b21_render, linear
from . import jmh_joint_float as floating, jmh_scenes as scenes, jmh_shadow as sh
from . import jmh_trio_blind as blind, jmh_trio_model as model


def coverage(mask):
    n = b21_render.LOCAL_TILE
    sums = np.pad(mask, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    area = sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]
    return float(mask.mean()), int(area.max(initial=0)) / n**2


def movement(lightness, region, scale):
    intended, local = coverage(region & (lightness >= .01))
    opposite = float(np.mean(region & (lightness <= -.01)))
    mean = float(lightness[region].mean()) if region.any() else 0.
    visible = (intended >= .005 * scale or local >= .25 * scale) and intended > opposite and mean > 0.
    return dict(intended=intended, local=local, opposite=opposite, mean=mean, visible=visible)


def difference(left, right, target=True):
    frame, local = coverage(target & (np.linalg.norm(left - right, axis=-1) >= b20_short.DISTANCE))
    evident = frame >= b20_short.MIN_FRACTION or local >= b21_render.LOCAL_FRACTION
    return dict(frame=frame, local=local, evident=evident)


def evidence(labs, regions, pivots, control, direction):
    """Measure edits from each original. A difference between originals cannot qualify a pair."""
    if ((control, direction) not in blind.GROUPS or set(labs) != set(blind.ROLES) or
            any(lab.shape != labs["left0"].shape or not np.isfinite(lab).all() for lab in labs.values())):
        raise ValueError("Expected two matching complete, finite brackets")
    changes = {side + size: labs[side + size] - labs[side + "0"] for side in blind.SIDES for size in "12"}
    # A pair must be distinguishable in the intended shadows. An unrelated
    # shift elsewhere, including the black bars of a letterboxed frame, is insufficient.
    target = np.zeros(changes["left2"].shape[:2], dtype=bool)
    effects, eligible = {}, True
    for side in blind.SIDES:
        source, tone, content = np.moveaxis(regions[side], -1, 0)
        # Exclude padding and negative J from the estimate of the intended positive-side effect.
        valid = (source >= 0.) & (content > .5)
        toe = valid & (tone <= .2)
        broad = valid & (tone > .2) & (tone < 1.)
        protected = [valid & (tone >= 1.)]
        if control == "black":
            target |= toe
            protected.append(broad)
        elif control == "brightness":
            target |= broad
        else:
            target |= toe | broad
        for size in (1, 2):
            role = side + str(size)
            delta = changes[role][..., 0] * direction
            if control == "contrast":
                pivot = pivots[role]
                if pivot is None or not 0. < pivot < float("inf"):
                    raise ValueError("Missing positive input pivot for contrast")
                # Both lobes of an intentional pivot must be visible and progress independently.
                parts = [movement(-delta, valid & (source < pivot) & (tone < 1.), .5 * size),
                         movement(delta, valid & (source > pivot) & (tone < 1.), .5 * size)]
            elif control == "black":
                parts = [movement(delta, toe, size)]
            else:
                parts = [movement(delta, broad, size)]
            spill = max((float(np.abs(delta[mask]).mean()) for mask in protected if mask.any()), default=0.)
            visible = all(p["visible"] and p["mean"] > spill for p in parts)
            effects[role] = dict(regions=parts, spill=spill, visible=visible)
            eligible &= visible
        eligible &= all(large["mean"] > small["mean"] for small, large in zip(
            effects[side + "1"]["regions"], effects[side + "2"]["regions"], strict=True))
    diff = difference(changes["left2"], changes["right2"], target)
    return dict(diff, effects=effects, eligible=bool(eligible and diff["evident"]))


def load(path, checksum, cohort, thumbnail=False):
    path = Path(path)
    if path.name not in scenes.reserved() or scenes.digest(path) != checksum:
        raise ValueError("Unexpected JMh reserve photograph")
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    xyz = b20_render.read_xyz(path, matrix)
    if thumbnail:
        height, width = xyz.shape[:2]
        size = round(512 * width / max(width, height)), round(512 * height / max(width, height))
        xyz = scenes._thumbnail(xyz, size).reshape(size[1], size[0], 3)
    return xyz @ linear.XYZ_D65_TO_AP1.T


def look_settings(decision, key, look, design_for=model.design):
    entry = decision["models"][key]
    display = {"mixed": True, "reset": False, **{r["grade"]: r["mode"] == "aces" for r in sh.frozen()["model"]["fits"]}}
    return design_for(entry["design"]), entry["looks"][look], display[look]


@partial(jax.jit, static_argnames=("design",))
def _light(design, theta, part):
    trace = sh.trace(design, theta, part)
    return jnp.stack((trace["input"][:, 0], trace["tone"][:, 0] / design.layout[1],
                      jnp.any(part != 0., axis=1)), axis=-1)


def render(scene, design, controls, display, path, icc, *, original=False, thumbnail=False):
    """Evaluate native pixels in bounded batches and screen the exact file on disk."""
    theta = sh.parameters(design, controls)
    n = 65536
    flat = scene.reshape(-1, 3)
    srgb = np.empty_like(flat, dtype=np.float64)
    bands = np.empty_like(flat, dtype=np.float64) if original else None
    for start in range(0, len(flat), n):
        part = flat[start:start + n]
        block = np.pad(part, ((0, n - len(part)), (0, 0)), mode="edge")
        rgb, ap1 = scenes._project(design, theta, block, display)
        if not np.isfinite(np.asarray(ap1)).all():
            raise ValueError("Nonfinite AP1 on a JMh shadow frame")
        srgb[start:start + n] = 255. * scenes._srgb(np.asarray(rgb)[:len(part)])
        if original:
            bands[start:start + n] = np.asarray(_light(design, theta, block))[:len(part)]
    if not np.isfinite(srgb).all() or original and not np.isfinite(bands).all():
        raise ValueError("Nonfinite display or lightness")
    codes = srgb.reshape(scene.shape)
    Image.fromarray(np.rint(codes).astype(np.uint8)).save(
        path, format="JPEG", quality=95 if thumbnail else 100, subsampling=0, progressive=False, icc_profile=icc)
    if thumbnail:
        return None
    with Image.open(path) as decoded:
        jpeg = b20_short.oklab(decoded.reduce(b20_short.BLOCK))
    return dict(jpeg=jpeg, floating=b20_short.oklab(floating.blocks(codes)),
                regions=floating.blocks(bands.reshape(scene.shape)) if original else None,
                path=path, sha256=scenes.digest(path))


def examples(decision, frames, output, icc):
    rows = []
    for path, checksum, cohort in frames:
        look = "mixed" if cohort == "SRIC" else "ev0-rgc-5219"
        scene = load(path, checksum, cohort, thumbnail=True)
        for index, key in enumerate(decision["preview"]):
            design, row, display = look_settings(decision, key, look)
            original = f"{look}-{index}.jpg"
            render(scene, design, row["controls"], display, output / original, icc, thumbnail=True)
            for number, edit in enumerate(row["edits"]):
                name = f"{look}-{index}-{number}.jpg"
                render(scene, design, edit["controls"], display, output / name, icc, thumbnail=True)
                rows.append(dict(key=key, look=look, source=Path(path).name, control=edit["control"],
                                 direction=edit["direction"], size=edit["size"], original=original, edited=name))
    return rows


def screen(decision, scene, source, output, icc, *, design_for=model.design, large_first=False):
    rows, keep, originals = [], set(), {}
    for i, (row, edits) in enumerate(blind.schedule(decision)):
        look = row["look"]
        if look != originals.get("look"):
            originals = dict(look=look)
        images, pivots, small = {}, {}, {}
        for side, pair in zip(blind.SIDES, edits, strict=True):
            design, start, display = look_settings(decision, row[side], look, design_for)
            if side not in originals:
                path = output / f"{i}-{side}0.jpg"
                originals[side] = render(scene, design, start["controls"], display, path, icc, original=True)
            images[side + "0"] = originals[side]
            for edit in pair:
                role = side + str(edit["size"])
                pivots[role] = edit.get("pivot_j", start.get("pivot_j"))
                args = (scene, design, edit["controls"], display, output / f"{i}-{role}.jpg", icc)
                if large_first and edit["size"] == 1:
                    small[role] = args
                else:
                    images[role] = render(*args)
        if large_first:
            # A whole-frame mask bounds every possible shadow mask from above.
            # Save two native renders only when the pair already cannot qualify.
            bounds = {kind: difference(*(images[s + "2"][kind] - images[s + "0"][kind] for s in blind.SIDES))
                      for kind in ("floating", "jpeg")}
            if not all(b["evident"] for b in bounds.values()):
                rows.append(dict(row, source=source, id=f"{source}/{i}", eligible=False, large_only=True,
                                 **{k: dict(b, eligible=False) for k, b in bounds.items()}))
                continue
            for role, args in small.items():
                images[role] = render(*args)
        bands = {side: originals[side]["regions"] for side in blind.SIDES}
        measured = {kind: evidence({k: image[kind] for k, image in images.items()}, bands, pivots,
                                   row["control"], row["direction"]) for kind in ("floating", "jpeg")}
        identical = (originals["left"]["sha256"] == originals["right"]["sha256"]
                     and np.array_equal(originals["left"]["floating"], originals["right"]["floating"]))
        passed = all(r["eligible"] for r in measured.values())
        row.update(id=f"{source}/{i}", source=source, eligible=passed,
                   originals="same" if identical else "different", **measured)
        if passed:
            row["images"] = {k: img["path"].name for k, img in images.items()}
            row["hashes"] = {k: img["sha256"] for k, img in images.items()}
            keep.update(row["images"].values())
        rows.append(row)
    for path in output.glob("*.jpg"):
        if path.name not in keep:
            path.unlink()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--examples", action="store_true")
    p.add_argument("--frame", nargs=3, action="append", required=True)
    for name in ("output-dir", "decision", "color"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    digest = scenes.digest(args.decision)
    decision = run.read(args.decision)
    icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    if args.examples:
        result = examples(decision, args.frame, out, icc)
        run.save(out, dict(decision_sha256=digest, examples=result), "examples.json")
        return
    [frame] = args.frame
    source = Path(frame[0]).name
    rows = screen(decision, load(*frame), source, out, icc) if len(decision["passing"]) >= 2 else []
    run.save(out, dict(decision_sha256=digest, source=source, cases=rows), "replay.json")


if __name__ == "__main__":
    main()
