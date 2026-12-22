"""Regenerate Rust notice archive targets from the central Cargo.lock."""

import sys

from rust_dependency_maintenance.regenerate import main


if __name__ == "__main__":
    sys.argv.append("--notices-only")
    raise SystemExit(main())
