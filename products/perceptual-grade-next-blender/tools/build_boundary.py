"""Build the compact per-working-space Output capacity resource offline."""
import argparse
import hashlib
import importlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from color_tools.kernel.boundary import (
    CAPACITY_SHAPE,
    RESOURCE_FLOATS,
    RESOURCE_NAME,
    RESOURCE_SCHEMA,
    _white_endpoint,
    build_capacity_tables,
)
from color_tools.kernel.prepare import prepare_tone
from color_tools.kernel.settings import SPACES


def generate_boundary(fl, aw, gamma):
    """Generate the complete raw capacity bank for one fixed viewing context."""
    tables = build_capacity_tables(fl, aw, gamma)
    if tables.shape != CAPACITY_SHAPE or tables.dtype != np.uint16:
        raise ValueError("Output-capacity generation returned an incompatible table bank")
    return {
        "fl": float(fl), "aw": float(aw), "gamma": float(gamma),
        "white": _white_endpoint(fl, aw, gamma), "tables": tables,
    }


def resource_payload(data):
    """Return canonical scalar metadata and compact raw working-space tables."""
    tables = np.asarray(data.get("tables"))
    expected = (CAPACITY_SHAPE, np.dtype("uint16"))
    if (tables.shape, tables.dtype) != expected:
        raise ValueError("Capacity resource requires the canonical raw table bank")
    payload = {name: np.asarray(data[name], dtype=np.float64) for name in RESOURCE_FLOATS}
    payload["tables"] = tables
    payload["schema"] = np.asarray(RESOURCE_SCHEMA, dtype=np.int64)
    return payload


def write_resource(path, payload):
    """Fixed ZIP metadata and member order make the NPZ byte-reproducible."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for name in sorted(payload):
            encoded = io.BytesIO()
            np.lib.format.write_array(
                encoded, np.asarray(payload[name]), allow_pickle=False,
            )
            member = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.create_system = 3
            member.external_attr = 0o600 << 16
            archive.writestr(member, encoded.getvalue(), compresslevel=9)


def source_hashes():
    names = (
        "color_tools.kernel.boundary", "color_tools.kernel.prepare",
        "color_tools.kernel.settings", "color_tools.color_core.linear",
        "color_tools.color_core.output_capacity",
    )
    paths = {
        "generator": Path(__file__),
        **{name: Path(importlib.import_module(name).__file__) for name in names},
    }
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in paths.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    before = source_hashes()
    context = prepare_tone()
    started = time.perf_counter()
    boundary = generate_boundary(context.fl, context.aw, context.gamma)
    generation_seconds = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / RESOURCE_NAME
    write_resource(path, resource_payload(boundary))
    after = source_hashes()
    if before != after:
        raise RuntimeError("Output-capacity sources changed during generation")
    tables = boundary["tables"]
    report = dict(
        schema=RESOURCE_SCHEMA,
        asset=RESOURCE_NAME,
        asset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=before,
        sources_stable_during_run=True,
        generation_seconds=generation_seconds,
        context=dict(fl=context.fl, aw=context.aw, gamma=context.gamma,
                     spaces=list(SPACES), rgb_minimum=0., rgb_maximum=1024.),
        capacity_sampling=dict(spaces=tables.shape[0],
                               hue_cells=tables.shape[2],
                               lightness_cells=tables.shape[1]),
        pixel_bytes=tables.nbytes,
        archive_bytes=path.stat().st_size,
        passed=True,
    )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
