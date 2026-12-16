"""Build the offline C–J comparison with the same cusp tables as XYZ Output."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from color_tools.color_core import linear
from color_tools.color_core.modcam16 import GAMMA
from color_tools.color_core.output_focus import ANCHORS, cusp_table
from color_tools.perceptual_grade_reference.appearance import response_constants
from color_tools.perceptual_grade_reference.cube import white_response


def parameters(dctl):
    controls = json.loads((dctl / "ui-spec.json").read_text())
    labels = json.loads((dctl / "cone-locales.json").read_text())["en"]
    sliders = {}
    for item in controls:
        if item["type"] == "DCTLUI_SLIDER_FLOAT" and item["name"] != "gamutSoftness" and any(
                stage.startswith("output_") for stage in item["stages"]):
            sliders[item["name"]] = {key: item[key] for key in ("default", "min", "max", "step")}
            sliders[item["name"]]["label"] = labels[item["label_id"]]

    fl, aw = response_constants(203.)
    selector = next(item for item in controls if item["name"] == "outputGamut")
    spaces = {"G_AP1": "ACEScg", "G_REC2020": "Linear Rec.2020", "G_REC709": "Linear Rec.709"}
    gamuts = []
    for key, label in zip(*selector["options"], strict=True):
        space = spaces[key]
        adaptation = linear.bradford(linear.D65, linear.SPACES[space][1])
        matrix = linear.mm(linear.xyz_to_rgb(space), adaptation)
        knots, heights = cusp_table(fl, aw, matrix)
        gamuts.append(dict(name=labels[label], hue=knots.tolist(), j=heights.tolist()))
    return dict(sliders=sliders, gamuts=gamuts, gamut=selector["default"], anchors=ANCHORS,
                white=100. * (3.05 * white_response(fl) / aw) ** GAMMA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--dctl", type=Path, required=True)
    parser.add_argument("--license", action="append", nargs=2, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return (args.sources / name).read_text(encoding="utf-8")

    data = json.dumps(parameters(args.dctl), separators=(",", ":"), allow_nan=False)
    html = read("index.html").replace("/* styles */", read("style.css")).replace("/* data */", data)
    for script in ("model", "plot", "app"):
        html = html.replace(f"/* {script} */", read(f"{script}.js"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    page = args.output_dir / "index.html"
    page.write_text(html, encoding="utf-8")
    with ZipFile(args.output_dir / "output-comparison.zip", "w") as archive:
        for name, path in [(page.name, page), *args.license]:
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, Path(path).read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    main()
