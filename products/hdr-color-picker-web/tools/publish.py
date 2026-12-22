"""Replace a website checkout's color-picker directory with the completed ZIP."""

import argparse
from importlib.resources import as_file, files
from pathlib import Path
import zipfile

from web_build.site_publish import publish_archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path,
        default=Path.home() / "workspace" / "rei277hz.github.io" / "color-picker",
        help="Site directory to replace inside a Git worktree (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        resources = files("hdr_color_picker_publish")
        with as_file(resources / "hdr-color-picker-web.zip") as archive, \
                as_file(resources / "manifest.json") as manifest:
            print(f"Using completed static-site ZIP: {archive}", flush=True)
            count = publish_archive(
                archive, manifest, args.destination, protected_paths=(Path(__file__),),
            )
        print(f"Published {count} files in {args.destination.expanduser().resolve()}")
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
        parser.exit(1, f"HDR Color Picker publication failed: {error}\n")


if __name__ == "__main__":
    main()
