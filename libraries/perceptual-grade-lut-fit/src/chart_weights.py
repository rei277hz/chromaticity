"""Photo mass on the shuffled XYZ chart, normalized separately for each half."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .weights import _scalar

PROFILE_NAME = "chart_photo_weights.npz"
EXPOSURES = ((-2, .1), (-1, .2), (0, .4), (1, .2), (2, .1))
RECIPE = "xyz-d65-modcam16-ucs-4nn-inverse-square-v1"


def _normalize(weights, chart):
    values = np.array(weights, dtype=np.float64, copy=True)
    if (values.shape != chart.holdout.shape or not np.isfinite(values).all()
            or np.any(values < 0.)):
        raise ValueError("Expected one nonnegative finite weight per chart pixel")
    for mask in chart.halves():
        total = values[mask].sum()
        if total <= 0. or not np.isfinite(total):
            raise ValueError("Each chart half needs positive photo mass")
        values[mask] /= total
    return values


def write_profile(path, chart, weights, photo_count, mean_distance):
    np.savez_compressed(path, format_version=1, recipe=RECIPE, chart_sha256=chart.digest,
                        weights=_normalize(weights, chart).astype("<f4"),
                        photo_count=photo_count, exposures=EXPOSURES,
                        mean_nearest_delta_e=mean_distance)


def load_profile(path, chart):
    data = Path(path).read_bytes()
    try:
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            if (_scalar(archive, "format_version", "iu") != 1
                    or _scalar(archive, "recipe", "U") != RECIPE
                    or not np.array_equal(archive["exposures"], EXPOSURES)):
                raise ValueError("Unsupported chart photo weighting recipe")
            if _scalar(archive, "chart_sha256", "U") != chart.digest:
                raise ValueError("Profile does not match the source chart and split")
            count = _scalar(archive, "photo_count", "iu")
            distance = archive["mean_nearest_delta_e"]
            if (count <= 0 or distance.shape != (2,) or not np.isfinite(distance).all()
                    or np.any(distance < 0.)):
                raise ValueError("Invalid photo count or distances")
            vector = archive["weights"]
            if vector.dtype != np.float32:
                raise ValueError("Expected float32 chart weights")
            weights = _normalize(vector, chart)
    except (KeyError, TypeError, ValueError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Invalid chart photo profile {path}: {exc}") from exc
    return weights, {
        "recipe": RECIPE, "photo_count": count, "exposures": EXPOSURES,
        "weights_sha256": sha256(data).hexdigest(),
        "mean_nearest_delta_e": dict(zip(("fit", "holdout"), distance.tolist(), strict=True)),
    }
