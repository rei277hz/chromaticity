"""Compare displayed previews during the Linear Gizmo's source-white drag."""

import argparse
import hashlib
from importlib.resources import files
import os
from pathlib import Path
import platform
import shutil
import tempfile
import traceback
from types import SimpleNamespace
import zipfile

from .preview_fps_source import write_calibration
from .shader_display_timing import _cpu_model, _run_session
from .stack_lut_timing import blender_binary
from .white_drag_timing_report import write_report


TARGET = "//products/perceptual-grade-next-blender/tools/reports:white_drag_timing"
SOURCE_SIZE = (3840, 2160)
DISPLAY_SIZE = (1920, 1080)
WORKER_THREADS = 16
VERSIONS = ("v56", "current")
MODES = ("drag", "trace", "replay_scope", "replay")
PROFILES = {"full": (5, 2, 10.), "smoke": (1, 1, 3.)}
SESSION_FILES = (
    "worker-report.json", "configuration.json", "captures.jsonl", "native.log", "xvfb.log",
)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _trajectory(session):
    accepted = session["white_drag"]["accepted"]
    if len(accepted) < 2:
        return []
    first_ns = accepted[0]["offset_ns"]
    return [{"offset_ns": event["offset_ns"] - first_ns, "xy": event["xy"]}
            for event in accepted]


def _collect_session(args, binary, runner, fixture, repository, scratch, evidence, ordinal, options):
    evidence.mkdir()
    try:
        result = _run_session(args, binary, runner, fixture, repository, scratch, ordinal,
                              options=options)
    except Exception:
        result = {"completed": False, "error": traceback.format_exc(), "captures": [],
                  "session": ordinal}
    for name in SESSION_FILES:
        if (scratch / name).is_file():
            shutil.copyfile(scratch / name, evidence / name)
    result["report_path"] = str(Path("sessions", evidence.name, "worker-report.json"))
    result["capture_trace_path"] = str(Path("sessions", evidence.name, "captures.jsonl"))
    if not result["completed"]:
        print(f"Session {ordinal + 1} failed: {result.get('error')} "
              f"{result.get('orchestrator_errors', '')}", flush=True)
        log = evidence / "native.log"
        if log.is_file():
            print(log.read_text(encoding="utf8", errors="replace")[-4000:], flush=True)
    return result


def run(profile, run_id, revision, worker_image, v56, output_dir):
    drag_pairs, diagnostic_pairs, duration = PROFILES[profile]
    resources = files(__package__)
    binary = blender_binary(resources / "blender")
    runner = Path(str(resources / "white_drag_timing_runner.py")).resolve()
    fixture = Path(str(resources / "xvfb")).resolve()
    archives = {"v56": v56.resolve(),
                "current": Path(str(resources / "extension.zip")).resolve()}
    output_dir = output_dir.resolve()
    sessions = output_dir / "sessions"
    sessions.mkdir(parents=True)
    affinity = sorted(os.sched_getaffinity(0))[:WORKER_THREADS]
    os.sched_setaffinity(0, affinity)
    args = SimpleNamespace(
        samples=0, drag_duration=duration, interval_ms=1000. / 60.,
        capture_interval_ms=5., warmup=2., timeout=120., window_size=DISPLAY_SIZE,
        capture_point_counts=(9,), threads=len(affinity),
    )
    report = {
        "schema": 1, "target": TARGET, "profile": profile, "run_id": run_id,
        "completed": False, "errors": [], "sessions": [],
        "archives": {version: {"file": archive.name, "sha256": _sha256(archive),
                               "revision": revision if version == "current" else None}
                     for version, archive in archives.items()},
        "environment": {
            "worker_image": worker_image, "platform": platform.platform(),
            "cpu_model": _cpu_model(), "cpu_affinity": affinity,
            "threads_requested": args.threads, "display": "Xvfb",
            "renderer": "Mesa llvmpipe", "display_size": DISPLAY_SIZE,
            "blender_binary_sha256": _sha256(binary),
        },
        "workload": {
            "drag_pairs": drag_pairs, "diagnostic_pairs": diagnostic_pairs,
            "drag_duration_seconds": duration, "warmup_seconds": args.warmup,
            "update_interval_ms": args.interval_ms, "capture_interval_ms": args.capture_interval_ms,
        },
    }
    with tempfile.TemporaryDirectory(prefix="pg-white-drag-") as temporary:
        root = Path(temporary)
        repositories = {}
        for version, archive in archives.items():
            repository = root / version
            package = repository / "perceptual_grade"
            package.mkdir(parents=True)
            with zipfile.ZipFile(archive) as bundled:
                bundled.extractall(package)
            repositories[version] = repository
        source = write_calibration(root, *SOURCE_SIZE)
        report["source"] = {"dimensions": SOURCE_SIZE, "sha256": _sha256(source),
                            "color_space": "Linear Rec.2020", "format": "OpenEXR float32"}
        trajectory = []
        for mode in MODES:
            if mode.startswith("replay") and not trajectory:
                report["errors"].append(f"{mode} requires a complete v56 source-white trajectory")
                continue
            pairs = drag_pairs if mode == "drag" else diagnostic_pairs
            for pair in range(pairs):
                order = VERSIONS if pair % 2 == 0 else tuple(reversed(VERSIONS))
                for version in order:
                    ordinal = len(report["sessions"])
                    name = f"{ordinal + 1:02d}-{mode}-{version}"
                    print(f"Starting {name} ({args.drag_duration:g} s)", flush=True)
                    result = _collect_session(
                        args, binary, runner, fixture, repositories[version], root / name,
                        sessions / name, ordinal,
                        {"white_drag": {"mode": mode, "source_path": str(source),
                                        "source_size": SOURCE_SIZE, "pair": pair,
                                        "delay": 1., "trajectory": trajectory}},
                    )
                    result.update(version=version, pair=pair, mode=mode,
                                  archive_sha256=report["archives"][version]["sha256"])
                    report["sessions"].append(result)
                    if mode == "trace" and version == "v56" and result["completed"] and not trajectory:
                        trajectory = _trajectory(result)
                        report["workload"]["replay_trajectory_session"] = name
    report["completed"] = not report["errors"] and all(
        session["completed"] for session in report["sessions"]
    )
    write_report(report, output_dir)
    print(f"Wrote {output_dir / 'report.md'} (completed={report['completed']})", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--worker-image", required=True)
    parser.add_argument("--v56", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    run(**vars(args))


if __name__ == "__main__":
    main()
