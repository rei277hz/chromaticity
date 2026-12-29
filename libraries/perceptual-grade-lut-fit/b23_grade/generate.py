"""Expose the B22 DCTL with a study-only switch at the shoulder call."""
import argparse
from pathlib import Path

from tests.support.dctl import FLOAT_TYPES, body, controls, entry


def header(source):
    grade = body(source)
    begin = "__DEVICE__ float3 pg_output_chart("
    call = "float retained = pg_pivot_excess("
    if grade.count(begin) != 1 or grade.count(call) != 1:
        raise ValueError("Expected a single B22 Output shoulder")
    yield grade.replace(begin, '#include "softness.h"\n' + begin).replace(call, "float retained = study_excess(")
    for item in controls(source):
        name = item["name"]
        if item["type"] == "DCTLUI_COMBO_BOX":
            yield "enum { " + ", ".join(item["options"][0]) + " };"
        if item["type"] in FLOAT_TYPES:
            yield f'static float {name} = {item["default"]}f;'
            yield f'static constexpr float {name}_min = {item["min"]}f, {name}_max = {item["max"]}f;'
        else:
            yield f'static int {name} = {int(item["default"])};'
    # Detect the real error branch separately from legitimate magenta.
    transform = entry(source)
    branch = "output = pg_error_color();"
    if transform.count(branch) != 1:
        raise ValueError("Expected the B22 error branch")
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
