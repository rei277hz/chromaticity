"""Normalized, red-fastest Resolve 3D cube lattice."""
from pathlib import Path

import numpy as np


def coordinates(size):
    blue, green, red = np.indices((size, size, size), dtype=np.float64)
    return np.column_stack((red.ravel(), green.ravel(), blue.ravel())) / (size - 1)


def load_cube(path, expected_size=33):
    size = None
    input_range = None
    rows = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "LUT_3D_SIZE" and len(fields) == 2 and size is None and not rows:
            size = int(fields[1])
            if size != expected_size:
                raise ValueError(f"Expected a {expected_size}³ LUT, got {size}³")
        elif fields[0] == "LUT_3D_INPUT_RANGE" and len(fields) == 3 and input_range is None and not rows:
            input_range = tuple(map(float, fields[1:]))
            if input_range != (0.0, 1.0):
                raise ValueError("Expected normalized Cineon coordinates in [0, 1]")
        elif size is not None and len(fields) == 3:
            try:
                rows.append(tuple(map(float, fields)))
            except ValueError as error:
                raise ValueError(f"Invalid cube row at line {line_number}") from error
        else:
            raise ValueError(f"Unexpected cube content at line {line_number}")
    if size is None or len(rows) != size**3:
        raise ValueError(f"Expected {expected_size**3} RGB triples, got {len(rows)}")
    codes = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(codes).all() or np.any((codes < 0) | (codes > 1)):
        raise ValueError("Expected finite normalized Rec.709 gamma 2.4 output")
    return coordinates(size), codes


def write_cube(path, display_codes):
    size = round(len(display_codes) ** (1.0 / 3.0))
    if np.shape(display_codes) != (size**3, 3):
        raise ValueError("Expected a complete cubic RGB lattice")
    header = (f"# Input: Cineon Log, Rec.709 primaries, normalized [0,1]\n"
              f"# Output: ACES 2.0 SDR 100 nits, Rec.709 D65, gamma 2.4\n"
              f"LUT_3D_SIZE {size}\nLUT_3D_INPUT_RANGE 0.0 1.0")
    np.savetxt(path, display_codes, fmt="%.12f", header=header, comments="")
