"""A02 with one fixed 1,000-nit destination for Tone and Toning."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from . import control_landmarks
from .a02_model import A02


# A deliberate physical landmark, outside the study's half-stop rounding grid.
HIGHLIGHTS_NITS = 1000.
ROUNDTRIP_TOLERANCE = 2.e-8
_HIGH = float(control_landmarks.neutral(HIGHLIGHTS_NITS))
A02_1000 = replace(A02, locations=(*A02.locations[:7], _HIGH, _HIGH, *A02.locations[9:]))
CODE = "A02-1000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = {"next": [{"code": CODE, "design": A02_1000.fields()}]}
    (args.output_dir / "result.json").write_text(json.dumps(selection, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
