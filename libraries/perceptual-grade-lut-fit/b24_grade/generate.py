"""Expose the emitted DCTL and its control defaults to the binary XYZ stream."""

import argparse
from pathlib import Path

from tests.support.dctl import FLOAT_TYPES, body, controls, entry


def header(source):
    yield body(source)
    for item in controls(source):
        name = item["name"]
        if item["type"] == "DCTLUI_COMBO_BOX":
            yield "enum { " + ", ".join(item["options"][0]) + " };"
        if item["type"] in FLOAT_TYPES:
            yield f'static float {name} = {item["default"]}f;'
            yield f'static constexpr float {name}_min = {item["min"]}f, {name}_max = {item["max"]}f;'
        else:
            yield f'static int {name} = {int(item["default"])};'
    # Distinguish invalid pixels from legitimate magenta.
    transform = entry(source)
    branch = "output = pg_error_color();"
    if transform.count(branch) != 1:
        raise ValueError("Expected one DCTL error branch")
    yield "static bool grade_failed = false;"
    yield transform.replace(branch, "{ grade_failed = true; " + branch + " }")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dctl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.dctl.read_text(encoding="utf-8")
    (args.output_dir / "grade.h").write_text("\n".join(header(source)), encoding="utf-8")


if __name__ == "__main__":
    main()
