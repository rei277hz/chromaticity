"""Measure the installed Linear Gizmo's source-white drag and replay its edits."""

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
from .white_drag_timing_report import session_plan, summarize_session, write_report


TARGET = "//products/perceptual-grade-next-blender/tools/reports:white_drag_timing"
SOURCE_SIZE = (3840, 2160)
DISPLAY_SIZE = (1920, 1080)
WORKER_THREADS = 16
PROFILES = {"full": (5, 2, 10.), "smoke": (1, 1, 3.)}
SESSION_FILES = (
    "worker-report.json", "configuration.json", "captures.jsonl", "native.log", "xvfb.log",
)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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


def run(profile, run_id, revision, worker_image, output_dir):
    drag_sessions, diagnostic_sessions, duration = PROFILES[profile]
    resources = files(__package__)
    binary = blender_binary(resources / "blender")
    runner = Path(str(resources / "white_drag_timing_runner.py")).resolve()
    fixture = Path(str(resources / "xvfb")).resolve()
    extension = Path(str(resources / "extension.zip")).resolve()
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
        "schema": 2, "target": TARGET, "profile": profile, "run_id": run_id,
        "errors": [], "sessions": [],
        "extension": {"file": extension.name, "sha256": _sha256(extension), "revision": revision},
        "environment": {
            "worker_image": worker_image, "platform": platform.platform(),
            "cpu_model": _cpu_model(), "cpu_affinity": affinity,
            "threads_requested": args.threads, "display": "Xvfb",
            "renderer": "Mesa llvmpipe", "display_size": DISPLAY_SIZE,
            "blender_binary_sha256": _sha256(binary),
        },
        "workload": {
            "drag_sessions": drag_sessions, "trace_sessions": diagnostic_sessions,
            "replay_pairs": diagnostic_sessions,
            "drag_duration_seconds": duration, "warmup_seconds": args.warmup,
            "update_interval_ms": args.interval_ms, "capture_interval_ms": args.capture_interval_ms,
        },
    }
    with tempfile.TemporaryDirectory(prefix="pg-white-drag-") as temporary:
        root = Path(temporary)
        repository = root / "repository"
        package = repository / "perceptual_grade"
        package.mkdir(parents=True)
        with zipfile.ZipFile(extension) as bundled:
            bundled.extractall(package)
        source = write_calibration(root, *SOURCE_SIZE)
        report["source"] = {"dimensions": SOURCE_SIZE, "sha256": _sha256(source),
                            "color_space": "Linear Rec.2020", "format": "OpenEXR float32"}
        rows = []
        trajectory = None
        for ordinal, (mode, trial) in enumerate(session_plan(drag_sessions, diagnostic_sessions)):
            options = {"mode": mode, "source_path": str(source), "source_size": SOURCE_SIZE}
            if mode in ("replay_scope", "replay"):
                if trajectory is None:
                    report["errors"].append("Replay requires a complete source-white trace.")
                    break
                options["trajectory"] = trajectory
            name = f"{ordinal + 1:02d}-{mode}"
            print(f"Starting {name} ({duration:g} s)", flush=True)
            result = _collect_session(
                args, binary, runner, fixture, repository, root / name,
                sessions / name, ordinal, {"white_drag": options},
            )
            result.update(trial=trial, mode=mode)
            report["sessions"].append(result)
            row = summarize_session(result, trajectory=options.get("trajectory"))
            rows.append(row)
            if mode == "trace" and row["valid"] and trajectory is None:
                trajectory = row["trajectory"]
                report["workload"]["replay_trajectory_session"] = name
    write_report(report, rows, output_dir)
    print(f"Wrote {output_dir / 'report.md'} (completed={report['completed']})", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--worker-image", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(**vars(args))
    if not report["completed"]:
        raise SystemExit("\n".join(["Incomplete white-drag measurement", *report["errors"]]))


if __name__ == "__main__":
    main()
