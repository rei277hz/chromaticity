"""Build the offline C–J comparison of both Direct Focus variants."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from color_tools.color_core.modcam16 import GAMMA
from color_tools.color_core.output_focus import ANCHORS
from color_tools.perceptual_grade_reference.appearance import response_constants
from color_tools.perceptual_grade_reference.cube import white_response


def parameters(dctl):
    controls = json.loads((dctl / "ui-spec.json").read_text())
    labels = json.loads((dctl / "cone-locales.json").read_text())["en"]

    def sliders(stage):
        result = {}
        for item in controls:
            if item["type"] == "DCTLUI_SLIDER_FLOAT" and stage in item["stages"]:
                ui = {key: item[key] for key in ("default", "min", "max", "step")}
                result[item["name"]] = dict(ui, label=labels[item["label_id"]])
        return result

    fl, aw = response_constants(203.)
    direct = sliders("output_direct_focus_chroma_rational")
    density = sliders("output_direct_focus_density_rational")
    return dict(sliders=dict(direct=direct, density=density),
                anchors=ANCHORS,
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
