"""Current LUT-fit profile. One frozen corpus measures two independent XYZ charts."""
from hashlib import sha256
from importlib.resources import files
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import chart_weights
from .weights import _scalar

PROFILE_NAME = "b22_photo_weights.npz"
RECIPE = "b22-equal-scene-" + chart_weights.RECIPE
CHARTS = {256: "shadow", 512: "validation"}


def corpus():
    return json.loads(files(__package__).joinpath("b22_corpus.json").read_text(encoding="utf-8"))


def manifest_bytes():
    return json.dumps(corpus(), sort_keys=True, separators=(",", ":")).encode("utf-8")


def load_profile(path, chart):
    """Require this corpus, recipe, source-chart pixels and split."""
    payload = Path(path).read_bytes()
    expected = manifest_bytes()
    corpus_sha256 = sha256(expected).hexdigest()
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            if (_scalar(archive, "format_version", "iu") != 1
                    or _scalar(archive, "recipe", "U") != RECIPE
                    or not np.array_equal(archive["exposures"], chart_weights.EXPOSURES)):
                raise ValueError("Unsupported B22 recipe")
            count = _scalar(archive, "photo_count", "iu")
            if (count != 100 or _scalar(archive, "corpus_sha256", "U") != corpus_sha256
                    or not np.array_equal(archive["manifest"], np.frombuffer(expected, dtype=np.uint8))):
                raise ValueError("Profile does not match the B22 corpus")
            key = CHARTS[chart.size]
            if _scalar(archive, key + "_sha256", "U") != chart.digest:
                raise ValueError("Profile does not match the source chart and split")
            distance = archive[key + "_mean_nearest_delta_e"]
            if distance.shape != (2,) or not np.isfinite(distance).all() or np.any(distance < 0.):
                raise ValueError("Invalid mean distances")
            vector = archive[key + "_weights"]
            if vector.dtype != np.float32 or vector.shape != chart.holdout.shape:
                raise ValueError("Expected one float32 weight per chart point")
            for mask in chart.halves():
                if abs(vector[mask].sum(dtype=np.float64) - 1.) > 1.e-7:
                    raise ValueError("Expected unit mass per chart half")
            weights = chart_weights._normalize(vector, chart)
    except (KeyError, TypeError, ValueError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Invalid B22 photo profile {path}: {exc}") from exc
    return weights, {
        "recipe": RECIPE, "photo_count": count, "exposures": chart_weights.EXPOSURES,
        "weights_sha256": sha256(payload).hexdigest(), "corpus_sha256": corpus_sha256,
        "chart_sha256": chart.digest,
        "mean_nearest_delta_e": dict(zip(("fit", "holdout"), distance.tolist(), strict=True)),
    }
