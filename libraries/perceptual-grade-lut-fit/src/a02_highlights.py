"""A02 with one fixed 1,000-nit destination for Tone and Toning."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from . import a02_spec, control_landmarks
from .a02_model import A02


# A deliberate physical landmark, outside the study's half-stop rounding grid.
HIGHLIGHTS_NITS = a02_spec.DESTINATIONS["highlights"]
ROUNDTRIP_TOLERANCE = 2.e-8
# Retain the fitter's FP64 nits conversion, including its exact archived rounding.
_TONE = tuple(map(control_landmarks.neutral, a02_spec.DESTINATIONS.values()))
_TINT = tuple(map(control_landmarks.neutral, a02_spec.TONING_NITS))
A02_1000 = replace(A02, floor=a02_spec.MIN_SLOPE, locations=(
    *_TONE[:2], *_TINT[:3], a02_spec.TRANSITION, _TONE[1], _TONE[2], _TINT[4], 0., a02_spec.PIVOT))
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
