"""Measure both strengths against Original and each other on the final JPEGs."""
import numpy as np
from PIL import Image

from . import b20_short, b21_render, jmh_blind as base


def orientation(control, direction):
    if control not in ("toe", "brightness") or direction not in (-1, 1):
        raise ValueError("Invalid shadow control or direction")
    return direction if control == "brightness" else -direction


def evidence(labs, control, direction, width):
    """Measure frame and local coverage in 4×4-block Oklab images."""
    sign = orientation(control, direction)
    original = labs["original"]
    if (set(labs) != set(base.ROLES) or width <= 0 or original.ndim != 3 or original.shape[-1] != 3
            or any(a.shape != original.shape or not np.isfinite(a).all() for a in labs.values())):
        raise ValueError("Expected five matching Oklab images")
    n = b21_render.LOCAL_TILE

    def coverage(mask):
        area = np.pad(mask, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
        tiles = area[n:, n:] - area[:-n, n:] - area[n:, :-n] + area[:-n, :-n]
        return float(mask.mean()), int(tiles.max(initial=0)) / n**2

    frame, local = coverage(np.linalg.norm(labs["left2"] - labs["right2"], axis=-1) >= b20_short.DISTANCE)
    evident = frame >= b20_short.MIN_FRACTION or local >= b21_render.LOCAL_FRACTION
    effect = {}
    for role in base.ROLES[1:]:
        signed = sign * (labs[role][..., 0] - original[..., 0])
        intended, peak = coverage(signed >= .01)
        opposite, mean = float(np.mean(signed <= -.01)), float(signed.mean())
        scale = int(role[-1])
        visible = (intended >= .005 * scale or peak >= .25 * scale) and intended > opposite and mean > 0.
        effect[role] = dict(intended=intended, opposite=opposite, mean=mean, local=peak, visible=visible)
    eligible = (evident and all(e["visible"] for e in effect.values()) and
                all(effect[s + "2"]["mean"] > effect[s + "1"]["mean"] for s in ("left", "right")))
    return dict(frame=frame, local=local, evident=evident, effect=effect, eligible=eligible)


def inspect(paths, row):
    """Recompute every visibility gate on the JPEG files that will actually be served."""
    labs, hashes, properties = {}, {}, set()
    for role, path in paths.items():
        hashes[role] = base.digest(path)
        with Image.open(path) as image:
            profile = image.info.get("icc_profile")
            if (image.format != "JPEG" or image.mode != "RGB" or not profile or
                    any(k in image.info for k in ("comment", "exif", "xmp"))):
                raise ValueError("Expected anonymous, color-managed sRGB JPEGs")
            properties.add((image.size, profile))
            labs[role] = b20_short.oklab(image.reduce(b20_short.BLOCK))
    if len(properties) != 1:
        raise ValueError("The original and all edits must have matching dimensions and profiles")
    (width, _), _ = properties.pop()
    return hashes, evidence(labs, row["control"], row["direction"], width)
