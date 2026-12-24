"""Linear XYZ D65 chart exchange and independent signed modCAM16 scoring."""
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np

from color_tools.color_core import linear
from color_tools.grading_image_study.chart_io import fingerprint, read_rgb
from color_tools.perceptual_grade_reference import appearance

WHITE = np.asarray(linear.xyz(linear.D65))
VIEWING_REFERENCE = 203.


def reference_ucs(xyz):
    """Compress physical signed J_A and opponent chroma, preserving hue."""
    cam = appearance.encode(xyz, WHITE, VIEWING_REFERENCE)
    j = 1.7 * cam.ja / (1. + .007 * np.abs(cam.ja))
    ab = cam.q[..., 1:]
    c = np.hypot(ab[..., 0], ab[..., 1])
    gain = np.divide((2.4 / .098) * np.log1p(.098 * c), c,
                     out=np.full_like(c, 2.4), where=c != 0.)
    return np.concatenate((j[..., None], ab * gain[..., None]), axis=-1)


def read_image(path, size):
    """R=X, G=Y, B=Z. Treat the values as linear XYZ even if a tool strips tags."""
    rgb, header = read_rgb(Path(path))
    if rgb[0].shape != (size, size):
        raise ValueError(f"{path}: expected a {size}×{size} chart, got {rgb[0].shape}")
    for key in ("dataWindow", "displayWindow"):
        if not np.array_equal(header.get(key), [[0, 0], [size - 1, size - 1]]):
            raise ValueError(f"{path}: {key} {header.get(key)!r} differs from the source chart")
    for key in ("colorSpace", "oiio:ColorSpace", "colorInteropID", "colorspace", "color_space"):
        if key in header and str(header[key]).strip().casefold() != "linear cie xyz d65":
            warnings.warn(f"{path}: treating {key}={header[key]!r} as raw linear XYZ D65")
    if "chromaticities" in header or header.get("acesImageContainerFlag", 0):
        warnings.warn(f"{path}: ignoring RGB color metadata, treating channels as XYZ D65")
    return np.stack(rgb, axis=-1).reshape(-1, 3).astype(np.float64)


@dataclass(frozen=True)
class Chart:
    pixels: np.ndarray
    region: np.ndarray
    holdout: np.ndarray
    regions: tuple[str, ...]
    size: int
    digest: str

    def halves(self):
        return (~self.holdout, self.holdout)


def load_chart(directory):
    """Read the study tool's declared Buck output without reconstructing its shuffle."""
    root = Path(directory)
    metadata = json.loads((root / "metadata.json").read_text())
    size = metadata["width"]
    sampling = metadata["sampling"]
    if (sampling["profile"] not in ("cube-regions", "shadow-regions", "validation-regions")
            or size != metadata["height"]
            or metadata["viewing_reference_nits"] != VIEWING_REFERENCE):
        raise ValueError("Expected a square D65 region chart at 203 nits")
    pixels = read_image(root / metadata["image_file"], size)
    split = metadata["fit_split"]
    with np.load(root / split["file"], allow_pickle=False) as data:
        region, holdout = data["region"], data["holdout"]
    names = tuple(r["name"] for r in sampling["regions"])
    if (region.dtype != np.uint8 or holdout.dtype != bool
            or region.shape != (len(pixels),) or holdout.shape != region.shape
            or np.any(region >= len(names))):
        raise ValueError("Invalid per-pixel region or holdout assignment")
    digest = fingerprint(pixels, region, holdout)
    if digest != split["chart_sha256"]:
        raise ValueError("Chart pixels or split do not match the chart fingerprint")
    for mask in (~holdout, holdout):
        if not np.array_equal(2 * np.bincount(region[mask], minlength=len(names)),
                              sampling["region_counts"]):
            raise ValueError("Chart split must balance each color region")
    return Chart(pixels, region, holdout, names, size, digest)
