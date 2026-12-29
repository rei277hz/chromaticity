"""Write the dependency-free landmark record from a passing B25 or B26 decision."""
import argparse
import json
from pathlib import Path
import re


def specification(record, *, precision=False):
    code = record["selected"]
    if not code:
        raise ValueError("No accepted layout to freeze")
    if precision and (not re.fullmatch(r"B26R?-[0-9]{3}", code)
                      or record["model"] != "B26-precision" or record["design"]["law"] != "precision"
                      or record["view"] != "opendrt-1.1.0-standard" or tuple(record["budget"]) != (4, 500)
                      or len(record["grades"]) != 9):
        raise ValueError("Expected an accepted B26 Precision OpenDRT rounding decision")
    grid = record["grid"]

    def light(key):
        nits = record["coordinates"][key]["nits"]
        if abs(nits - 1000.) < 1.e-9:
            return "1000."
        if abs(nits - 203. * .18) < 1.e-10:
            return ".18 * REFERENCE"
        return f"REFERENCE * 2.**({grid[key]})"

    positions = tuple(grid[name] for name in ("saturation_low", "saturation_lower_bend",
                                               "saturation_mid", "saturation_upper_bend"))
    law = '\nLAW = "precision"' if precision else ""
    peak = light("regional_peak")
    peak_line = (f"REGIONAL_PEAK_NITS = {peak}\nREGIONAL_PEAK = neutral(REGIONAL_PEAK_NITS)"
                 if precision else f"REGIONAL_PEAK = neutral({peak})")
    # The two unused legacy slots are supplied at the adapter only. They
    # have no fitted value and the fixed Output does not consume them.
    return f'''"""Frozen {code} photographic landmarks for the T17 Grade with B22 Output."""
from .a02_spec import REFERENCE, neutral
from .b16_spec import LOCATIONS as _LEGACY


MODEL = "{code}"{law}
TONE_NITS = ({light("tone_low_midtones")}, {light("tone_midtones")}, {light("tone_peak")})
TONING_NITS = ({light("toning_shadows")}, {light("toning_low_midtones")},
               {light("toning_midtones")}, {light("toning_highlights")})
BLACK_ENDPOINT = {grid["black_endpoint"]}
PIVOT = {grid["saturation_pivot"]}
SATURATION = {(*positions, 1.)}
{peak_line}

# The numerical kernel retains the original T17 knot-vector order.
_tone = tuple(map(neutral, TONE_NITS))
_toning = tuple(map(neutral, TONING_NITS))
LOCATIONS = (*_tone[:2], *_toning[:3], _LEGACY[5], BLACK_ENDPOINT, _tone[2], _toning[3], 0., PIVOT)
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selected", type=Path, required=True)
    p.add_argument("--precision", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    content = specification(json.loads(args.selected.read_text()), precision=args.precision)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / ("b26_spec.py" if args.precision else "b25_spec.py")).write_text(content)


if __name__ == "__main__":
    main()
