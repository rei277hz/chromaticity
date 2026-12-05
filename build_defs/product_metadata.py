"""Generate product metadata from the shared publication version registry."""

import argparse
from pathlib import Path
import re
import tomllib


VERSION_PATTERN = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)",
)


def generate_metadata(versions_path, product, templates, output_dir):
    versions = tomllib.loads(Path(versions_path).read_text(encoding="utf-8"))
    product_data = versions.get(product)
    version = product_data.get("version") if isinstance(product_data, dict) else None
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"Missing or invalid version for product {product!r}")

    output_root = Path(output_dir)
    for template_path, output_path in templates:
        template_text = Path(template_path).read_text(encoding="utf-8")
        metadata = tomllib.loads(template_text)
        if not isinstance(metadata.get("id"), str) or not metadata["id"]:
            raise ValueError(f"Metadata template {template_path} has no product ID")
        if "version" in metadata:
            raise ValueError(f"Metadata template {template_path} contains an independent version")

        lines = template_text.splitlines()
        id_lines = [index for index, line in enumerate(lines) if line.startswith("id = ")]
        if len(id_lines) != 1:
            raise ValueError(f"Metadata template {template_path} must contain exactly one top-level id")
        lines.insert(id_lines[0] + 1, f'version = "{version}"')

        destination = output_root / output_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions-file", type=Path, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--template", action="append", nargs=2, required=True,
                        metavar=("TEMPLATE", "OUTPUT"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    generate_metadata(args.versions_file, args.product, args.template, args.output_dir)


if __name__ == "__main__":
    main()
