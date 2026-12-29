"""Expose the standalone T17 DCTL's reset values and picker indices to the photo renderer."""

import argparse
from pathlib import Path

from tests.support.dctl import FLOAT_TYPES, body, controls, entry


def header(source):
    # Hook the one Output call in the host only. Keep all ordinary output
    # paths and the rest of the actual DCTL available without substitutions.
    grade = body(source)
    begin = "__DEVICE__ int pg_settings_valid(PGSettings s)"
    call = "q = pg_output_chart(q, s);"
    if grade.count(begin) != 1 or grade.count(call) != 1:
        raise ValueError("Expected a single T17 output stage")
    yield grade.replace(begin, '#include "ray.h"\n' + begin).replace(call, "q = review_output(q, s);")
    for item in controls(source):
        name = item["name"]
        if item["type"] == "DCTLUI_COMBO_BOX":
            yield "enum { " + ", ".join(item["options"][0]) + " };"
        if item["type"] in FLOAT_TYPES:
            yield f'static float {name} = {item["default"]}f;'
            yield f'static constexpr float {name}_min = {item["min"]}f, {name}_max = {item["max"]}f;'
        else:
            yield f'static int {name} = {int(item["default"])};'
    # An invalid pixel invalidates the review. Keep real magenta pixels distinct
    # from the identical DCTL error color by observing the actual error branch.
    transform = entry(source)
    branch = "return pg_error_color();"
    if transform.count(branch) != 1:
        raise ValueError("Expected the DCTL invalid-result branch")
    yield "static bool grade_failed = false;"
    yield transform.replace(branch, "{ grade_failed = true; return pg_error_color(); }")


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
