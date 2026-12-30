"""Package the same calibrated cone samples used by LUT fit and the DCTL."""
import argparse
import base64
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    table = np.load(args.table, allow_pickle=False)
    if table.shape != (3, 33, 99) or not (np.isfinite(table).all() and np.all(table > 0)):
        raise ValueError("Unexpected cone capacity data")
    payload = base64.b85encode(table.astype("<f4").tobytes())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pg011_capacity.py").write_text(
        '"""Generated cone samples in AP1, Rec.2020, Rec.709 order."""\n'
        'from base64 import b85decode\nimport numpy as np\n\n'
        f'TABLE = np.frombuffer(b85decode({payload!r}), dtype="<f4").reshape(3, 33, 99)\n'
    )


if __name__ == "__main__":
    main()
