"""Contact sheet of source photographs for selecting crops before rendering."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import generate_photo_weights as photos


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = photos.photo_paths(args.photos)
    catalog = {}
    sheet = Image.new("RGB", (4 * 400, 280 * ((len(paths) + 3) // 4)), "#222222")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(paths):
        channels = photos._read_rgb(path)
        h, w = channels[0].shape
        catalog[path.name] = dict(width=w, height=h, sha256=fingerprint(path))
        # Only a source locator. No Grade, compression candidate or display look.
        step = max(1, min(w // 400, h // 260))
        rgb = np.stack([c[::step, ::step] for c in channels], axis=-1)
        rgb = np.maximum(0., rgb @ photos.REC2020_TO_REC709.T)
        thumb = Image.fromarray(np.rint(255 * (rgb / (rgb + .7)) ** (1. / 2.2)).astype("uint8"))
        thumb.thumbnail((396, 258))
        x, y = i % 4 * 400, i // 4 * 280
        sheet.paste(thumb, (x, y))
        draw.text((x, y + 260), f"{path.name}    {w} x {h}")
    sheet.save(args.output_dir / "contact.jpg", quality=94, subsampling=0)
    (args.output_dir / "sources.json").write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    main()
