"""Compile the emitted transform with all Resolve controls injectable at runtime."""
import argparse
from pathlib import Path

from tests.support.dctl import FLOAT_TYPES, body, controls, entry, filename


def host_source(source):
    declarations, formats, addresses = [], [], []
    for item in controls(source):
        name = item["name"]
        is_float = item["type"] in FLOAT_TYPES
        declarations.append(f'{"float" if is_float else "int"} {name};')
        formats.append("%f" if is_float else "%d")
        addresses.append("&" + name)
    variables = "\n".join(declarations)
    return f"""#include "float3.h"
#include <stdio.h>
#include <string.h>
{body(source)}
{variables}
{entry(source)}
// Expose exactly J=0 without the rounding of an XYZ encode/decode.
float3 shadow_probe(float3 q) {{
    PGSettings s = {{}};
    s.sourceEV.x = ui_toe_lift_ev;
    s.shadowSat = ui_shadow_saturation;
    return ui_mode == 1 ? pg_tone(pg_regional(q, s, 1), s, 1)
                        : pg_regional(pg_tone(q, s, 0), s, 0);
}}
float3 output_probe(float3 q) {{
    PGSettings s = {{}};
    s.mode = ui_mode;
    s.protection = ui_protection;
    s.compressionReach = ui_compression_reach;
    s.density = ui_compression_density;
    return pg_output_chart(q, s);
}}
int main(int argc, char **argv) {{
    bool enter_only = argc == 2 && strcmp(argv[1], "--enter") == 0;
    bool shadow_only = argc == 2 && strcmp(argv[1], "--shadow") == 0;
    bool output_only = argc == 2 && strcmp(argv[1], "--output") == 0;
    if (argc != 1 && !enter_only && !shadow_only && !output_only) return 2;
    if (scanf("{"".join(formats)}", {", ".join(addresses)}) != {len(addresses)}) return 2;
    float red, green, blue;
    int width, height, x, y;
    int fields;
    while ((fields = scanf("%f%f%f%d%d%d%d", &red, &green, &blue, &width, &height, &x, &y)) == 7) {{
        float3 pixel = output_only ? output_probe(make_float3(red, green, blue))
                       : shadow_only ? shadow_probe(make_float3(red, green, blue))
                       : enter_only ? pg_enter(make_float3(red, green, blue))
                                  : transform(width, height, x, y, red, green, blue);
        printf("%.9g %.9g %.9g\\n", pixel.x, pixel.y, pixel.z);
    }}
    return fields == EOF ? 0 : 2;
}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dctl-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = (args.dctl_dir / filename()).read_text(encoding="utf-8")
    (args.output_dir / "host.cpp").write_text(host_source(source))


if __name__ == "__main__":
    main()
