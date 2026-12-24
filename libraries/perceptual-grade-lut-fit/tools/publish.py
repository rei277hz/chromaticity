"""Publish the completed LUT fit explorer into a website checkout."""

import argparse
from importlib.resources import as_file, files
from pathlib import Path
import zipfile

from web_build.site_publish import publish_archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path,
        default=Path.home() / "workspace" / "rei277hz.github.io" / "lut-fit",
        help="Study directory to replace inside a Git worktree (default %(default)s)",
    )
    args = parser.parse_args(argv)
    resources = files("lut_fit_publish")
    try:
        with as_file(resources / "lut-fit.zip") as archive, as_file(resources / "manifest.json") as manifest:
            publish_archive(
                archive, manifest, args.destination,
                site_name="Perceptual Grade LUT Fit Study",
                protected_paths=(Path(__file__),),
                standalone_html=True,
            )
        print(f"Published {args.destination.expanduser().resolve() / 'index.html'}")
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as error:
        parser.exit(1, f"LUT fit publication failed. {error}\n")


if __name__ == "__main__":
    main()
