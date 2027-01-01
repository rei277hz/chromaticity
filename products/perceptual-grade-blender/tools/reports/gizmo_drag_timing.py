"""Run one installed Gizmo timing session and collect independent X11 evidence."""

import argparse
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile

from .shader_display_timing import _cpu_model, _run_session
from .stack_lut_timing import blender_binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--session", required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--other-editor", choices=("node", "text"), required=True)
    args = parser.parse_args()
    node, shading = args.session.split("_")
    resources = files(__package__)
    extension = Path(str(resources / "extension.zip")).resolve()
    runner = Path(str(resources / "gizmo_drag_runner.py")).resolve()
    fixture = Path(str(resources / "appearance_distribution_e2e_timing_runner.py")).resolve()
    smoke = args.profile == "smoke"
    settings = SimpleNamespace(samples=2 if smoke else 10, drag_duration=2. if smoke else 6.,
                               interval_ms=1000. / 60., capture_interval_ms=5.,
                               warmup=2, timeout=540., capture_point_counts=(48, 96))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pg-gizmo-") as directory:
        root = Path(directory)
        repository = root / "repository"
        with zipfile.ZipFile(extension) as archive:
            archive.extractall(repository / "perceptual_grade")
        result = _run_session(
            settings, blender_binary(resources / "blender"), runner,
            Path(str(resources / "xvfb")).resolve(), repository, root / "native", 0,
            options={"fixture": str(fixture), "scenario": args.session, "with_stack": node == "stack",
                     "other_editor": args.other_editor,
                     "shading": shading.upper(), "smoke": smoke, "iterations": settings.samples},
        )
    if not result["completed"]:
        raise RuntimeError(result.get("traceback") or result.get("error", "Incomplete Gizmo session"))
    # Keep every sample interval. Deduplicate the actual 5x5 RGB observations
    # so a user can audit pixel changes without thousands of identical rows.
    palettes = {}
    for capture in result.pop("captures"):
        trial = result["trials"][capture["request_id"]]
        colors = capture["observed"]
        if len(colors) != 48 * len(trial["plots"]):
            raise ValueError("X11 sample count does not match the observed plots")
        hashes = []
        for offset in range(0, len(colors), 48):
            palette = colors[offset:offset + 48]
            digest = hashlib.blake2s(bytes(v for rgb in palette for v in rgb), digest_size=12).hexdigest()
            palettes[digest] = palette
            hashes.append(digest)
        trial["captures"].append([capture["start_ns"], capture["end_ns"], *hashes])
    for name in ("command", "report_path", "capture_trace_path", "session"):
        result.pop(name, None)
    result.update(palettes=palettes, session=args.session, profile=args.profile, run_id=args.run_id,
                  cpu=_cpu_model(), extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest())
    (args.output_dir / "session.json").write_text(json.dumps(result, allow_nan=False) + "\n",
                                                  encoding="utf8")


if __name__ == "__main__":
    main()
