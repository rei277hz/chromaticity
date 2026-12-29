"""Pack the frozen PG cone calibration without recomputing any samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    digest = sha256(args.samples.read_bytes()).hexdigest()
    if digest != "e209e737e972821935acf49e16262495e88ddd0f5e8c74f61b55d7799bdaa496":
        raise ValueError("Unexpected PG cone calibration")
    table = np.load(args.samples, allow_pickle=False)
    if table.shape != (3, 33, 99) or table.dtype != np.dtype("<f4"):
        raise ValueError("Expected three 33-row float32 cone tables")
    if not (np.isfinite(table).all() and (table > 0).all() and
            (np.diff(table[..., :3], axis=-1) > 0).all() and
            (table[..., 2] < table[..., 0] + 360).all()):
        raise ValueError("Invalid moving primary hues or inverse radii")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "b27_cone.npy", np.ascontiguousarray(table), allow_pickle=False)
    metadata = dict(sha256=digest, gamuts=["ap1", "rec2020", "rec709"], shape=table.shape,
                    bytes=table.nbytes, dtype=table.dtype.str)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
