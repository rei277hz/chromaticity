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
int main(int argc, char **argv) {{
    bool enter_only = argc == 2 && strcmp(argv[1], "--enter") == 0;
    if (argc != 1 && !enter_only) return 2;
    if (scanf("{"".join(formats)}", {", ".join(addresses)}) != {len(addresses)}) return 2;
    float red, green, blue;
    int width, height, x, y;
    int fields;
    while ((fields = scanf("%f%f%f%d%d%d%d", &red, &green, &blue, &width, &height, &x, &y)) == 7) {{
        float3 pixel = enter_only ? pg_enter(make_float3(red, green, blue))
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
