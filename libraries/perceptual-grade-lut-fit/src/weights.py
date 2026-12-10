"""Versioned photo weights in the .cube file's red-fastest row order."""
from hashlib import sha256
from importlib.resources import files
from io import BytesIO
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

LATTICE_SIZE = 33
VERTEX_COUNT = LATTICE_SIZE ** 3
PROFILE_NAME = "photo_weights.npz"
_SCHEMA = {
    "format_version": 1,
    "recipe_version": 1,
    "lattice_size": LATTICE_SIZE,
    "order": "red-fastest",
}


def _normalized(vector):
    weights = np.asarray(vector, dtype=np.float64)
    if weights.shape != (VERTEX_COUNT,):
        raise ValueError(f"expected {VERTEX_COUNT} weights, got shape {weights.shape}")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("weights must be finite and nonnegative")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("total weight must be positive and finite")
    return weights / total


def write_profile(path, vector, photo_count):
    """Normalize the accumulated mass and atomically publish a compact NPZ."""
    photo_count = index(photo_count)
    if photo_count <= 0:
        raise ValueError("photo_count must be positive")
    weights = _normalized(vector).astype("<f4")
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / PROFILE_NAME
        np.savez_compressed(tmp, weights=weights, **_SCHEMA, photo_count=photo_count)
        tmp.replace(path)


def _scalar(archive, key, kinds):
    field = archive[key]
    if field.shape != () or field.dtype.kind not in kinds:
        raise ValueError(f"invalid {key} metadata")
    return field.item()


def load_profile(selection=None):
    """Load the packaged profile, a supplied NPZ, or the historical uniform loss."""
    if selection == "uniform":
        return None, {"weights": "uniform", "supported_vertices": VERTEX_COUNT}
    path = (files(__package__).joinpath(PROFILE_NAME)
            if selection is None else Path(selection))
    data = path.read_bytes()
    try:
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            for key, expected in _SCHEMA.items():
                actual = _scalar(archive, key, "U" if key == "order" else "iu")
                if actual != expected:
                    raise ValueError(f"unsupported {key} {actual!r}, expected {expected!r}")
            photo_count = _scalar(archive, "photo_count", "iu")
            if photo_count <= 0:
                raise ValueError("photo_count must be positive")
            vector = archive["weights"]
            if vector.dtype.kind != "f" or vector.dtype.itemsize != 4:
                raise ValueError("expected float32 weights")
            weights = _normalized(vector)
    except (KeyError, TypeError, ValueError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Invalid weight profile {path}: {exc}") from exc
    return weights, {
        "weights": "photo",
        "weights_sha256": sha256(data).hexdigest(),
        "photo_count": photo_count,
        "supported_vertices": int(np.count_nonzero(weights)),
    }
