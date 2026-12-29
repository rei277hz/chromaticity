"""Collect the verified B21 EXRs, a provenance table and a full-frame contact sheet."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw


README = """# B21 source frames

Browse `contact.jpg` and match the frame number to `index` in `catalog.csv`.
Each thumbnail shows the whole frame through the same AgX view in sRGB.
The numbers refer to this catalog only. For color work, open the original
file in `exr/` and use the input color space listed in `source_space`.
The catalog includes each upstream URL and the verified SHA-256 digest.

## Coverage

The two outside fractions measure how much of the original frame falls
outside the linear Rec.709 or AP1 primaries. Each is a fraction of **all**
pixels. For example, 0.02 means 2%. A pixel counts when its XYZ D65 Y
exceeds 0.001 and its RGB channels in the specified space satisfy
`min(R,G,B) < -0.01 × max(|R|,|G|,|B|)`. The test has no upper brightness
limit. These figures describe the source material and say nothing about
which rendering a viewer prefers.

## Sources and rights

SRIC frames come from the [Scene-Referred Image Collection](https://github.com/gralk/images).
ACES and ACES graded frames come from the
[Academy's sample frames](https://github.com/ampas/ACES_ODT_SampleFrames).
The graded set includes an existing grade. Keep this collection for private
evaluation. Check the upstream credits and permissions for each frame
before sharing any originals or previews.
"""


def collect(frames, output):
    exrs = output / "exr"
    exrs.mkdir(parents=True, exist_ok=True)
    columns = min(4, len(frames))
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 376 + 16, rows * 276 + 16), "#202020")
    draw = ImageDraw.Draw(sheet)
    with (output / "catalog.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "title", "cohort", "source", "width", "height", "source_space",
                         "rec709_outside_fraction", "ap1_outside_fraction", "url", "sha256"))
        for i, (exr, recipe, preview) in enumerate(frames):
            info = json.loads(recipe.read_text(encoding="utf-8"))
            name = info["source"]
            destination = exrs / name
            if Path(name).name != name or not name.lower().endswith(".exr") or destination.exists():
                raise ValueError(f"Invalid or duplicate EXR filename: {name}")
            copyfile(exr, destination)
            with destination.open("rb") as source:
                digest = file_digest(source, "sha256").hexdigest()
            if digest != info["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {name}")

            width, height = info["width"], info["height"]
            outside = info["outside_fraction"]
            writer.writerow((i + 1, info["title"], info["cohort"], name, width, height, info["source_space"],
                             outside["rec709"], outside["ap1"], info["url"], digest))
            x, y = 16 + i % columns * 376, 16 + i // columns * 276
            draw.rectangle((x, y, x + 359, y + 209), fill="#161616")
            with Image.open(preview) as image:
                image.thumbnail((360, 210))
                sheet.paste(image, (x + (360 - image.width) // 2, y + (210 - image.height) // 2))
                if i == 0 and "icc_profile" in image.info:
                    sheet.info["icc_profile"] = image.info["icc_profile"]
            caption = f"{i + 1:02d}   {info['title']}"
            while draw.textlength(caption, font_size=17) > 360:
                caption = caption[:-4] + "..."
            draw.text((x, y + 216), caption, fill="#fafafa", font_size=17)
            draw.text((x, y + 238), f"{info['cohort']}   /   {width} x {height}", fill="#bdbdbd", font_size=14)
    sheet.save(output / "contact.jpg", quality=94, subsampling=0, icc_profile=sheet.info.get("icc_profile"))
    (output / "README.md").write_text(README, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, nargs=3, action="append", required=True,
                        metavar=("EXR", "RECIPE_JSON", "PREVIEW_JPG"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    collect(args.frame, args.output_dir)


if __name__ == "__main__":
    main()
