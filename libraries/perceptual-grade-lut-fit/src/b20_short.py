"""Filter the anonymous B20 JPEG pairs for visible color differences."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image

from . import b20_pack


BLOCK = 4
DISTANCE = .025
MIN_FRACTION = .005


def oklab(image):
    """Use the published linear sRGB to OKLab matrices after decoding the transfer."""
    v = np.asarray(image, dtype=np.float64) / 255.
    rgb = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    lms = rgb @ np.array([
        [.4122214708, .5363325363, .0514459929],
        [.2119034982, .6806995451, .1073969566],
        [.0883024619, .2817188376, .6299787005],
    ]).T
    return np.cbrt(lms) @ np.array([
        [.2104542553, .7936177850, -.0040720468],
        [1.9779984951, -2.4285922050, .4505937099],
        [.0259040371, .7827717662, -.8086757660],
    ]).T


def evident(a, b):
    if a.size != b.size or a.mode != "RGB" or b.mode != "RGB":
        raise ValueError("Expected two matching RGB frames")
    # Compare local averages to suppress isolated JPEG noise. Both original
    # full-size images are copied verbatim if the pair qualifies.
    delta = oklab(a.reduce(BLOCK)) - oklab(b.reduce(BLOCK))
    return np.mean(np.linalg.norm(delta, axis=-1) >= DISTANCE) >= MIN_FRACTION


def package(review, static, output):
    manifest = json.loads((review / "reveal/manifest.json").read_text())
    key = json.loads((review / "reveal/key.json").read_text())
    if manifest["study_id"] != key["study_id"] or len(key["pairs"]) != 384:
        raise ValueError("Expected the complete B20 review and matching key")

    def keep(number):
        with Image.open(review / f"pairs/{number}-A.jpg") as a, Image.open(review / f"pairs/{number}-B.jpg") as b:
            return evident(a, b)

    # The decision only sees the pixels. Retain B20 order, IDs and assignments
    # so scores and notes can transfer directly from the full review.
    with ThreadPoolExecutor(max_workers=4) as pool:
        decisions = pool.map(keep, (row["pair"] for row in key["pairs"]))
        pairs = [row for row, include in zip(key["pairs"], decisions, strict=True) if include]

    (output / "pairs").mkdir(parents=True)
    hashes = {}
    for row in pairs:
        for side in "AB":
            filename = f"{row['pair']}-{side}.jpg"
            source = review / "pairs" / filename
            digest = b20_pack.digest(source)
            if digest != manifest["jpeg_sha256"][filename]:
                raise ValueError(f"B20 checksum mismatch for {filename}")
            copyfile(source, output / "pairs" / filename)
            hashes[filename] = digest
    sources = {row["source"]: manifest["sources"][row["source"]] for row in pairs}
    subset = dict(parent_study_id=manifest["study_id"], sources=sources, pipeline=manifest["pipeline"],
                  jpeg_sha256=hashes, selection=dict(srgb_block=BLOCK, oklab_distance=DISTANCE,
                                                     minimum_fraction=MIN_FRACTION))
    b20_pack.write_review(output, static, subset, pairs, short=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "static", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    package(args.review, args.static, args.output_dir)


if __name__ == "__main__":
    main()
