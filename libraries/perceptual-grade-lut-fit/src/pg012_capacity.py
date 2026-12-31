"""Build the three conservative PG 0.1.2 JMh tables outside the pixel path."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np
from . import b16_cone, linear, ok_jmh, ok_jmh_audit, pg012_spec as spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    path = parser.parse_args().output_dir
    path.mkdir(parents=True, exist_ok=True)
    audit = ok_jmh_audit.audit()
    table = path / "pg012_capacity.npy"
    np.save(table, ok_jmh.tables(), allow_pickle=False)
    audit.update(model=spec.MODEL, order=b16_cone.GAMUTS, sha256=sha256(table.read_bytes()).hexdigest(),
                 to_cones=ok_jmh._TO_CONES.tolist(), to_ap1=ok_jmh._TO_AP1.tolist(),
                 xyz_d65_to_cones=(ok_jmh._TO_CONES @ linear.XYZ_D65_TO_AP1).tolist(),
                 cones_to_xyz_d65=(linear.AP1_TO_XYZ_D65 @ ok_jmh._TO_AP1).tolist())
    (path / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
