"""Measure connected and muted Grade FPS in Blender's interactive previews."""

import argparse
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile

from .preview_fps_source import write_calibration, write_sequence
from .preview_fps_timing_report import (
    CAPTURE_INTERVAL_MS, DISPLAY_SIZE, PROFILE_CASES,
    BANK_PREPARATION_SAMPLES, REPORT_SCHEMA, WARMUP_SECONDS, WINDOW_SECONDS, WORKLOADS,
    write_report,
)
from .shader_display_timing import _run_session
from .stack_lut_timing import blender_binary


TARGET = "//products/perceptual-grade-next-blender/tools/reports:preview_fps_timing"
MAX_TIMEOUT_SECONDS = 240.


def _source_count(profile):
    duration = WINDOW_SECONDS[profile]
    _, _, demands = PROFILE_CASES[profile]
    highest_demand = max(demands)
    return highest_demand * (WARMUP_SECONDS + duration + 2) + 1


def _case_profile(duration):
    return SimpleNamespace(
        sessions=1, samples=0, drag_duration=duration, interval_ms=0.,
        capture_interval_ms=CAPTURE_INTERVAL_MS, warmup=WARMUP_SECONDS,
        timeout=MAX_TIMEOUT_SECONDS, plot_pressure_duration=1.,
        plot_pressure_interval_ms=2., playback=True, material_playback=False,
        gizmo=False, window_size=DISPLAY_SIZE, capture_point_counts=(5, 9),
        threads=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    )


def _run_case(args, binary, runner, display, repository, config, ordinal):
    directory = args.output_dir / "sessions" / f"case-{ordinal:03d}"
    profile = _case_profile(WINDOW_SECONDS[args.profile])
    result = _run_session(profile, binary, runner, display, repository, directory, ordinal,
                          options=config)
    if not result.get("completed"):
        log = directory / "native.log"
        native_log = log.read_text(encoding="utf-8", errors="replace")[-6000:] if log.exists() else ""
        raise RuntimeError(
            f"Preview FPS case {ordinal} failed: {result.get('error')} "
            f"{result.get('orchestrator_errors')}\n{native_log}"
        )
    return result


def run(profile, run_id, worker_image, output_dir):
    if profile not in WINDOW_SECONDS:
        raise ValueError(f"Unknown preview FPS profile {profile}")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions = output_dir / "sessions"
    sessions.mkdir(exist_ok=True)
    if any(sessions.iterdir()):
        raise ValueError(f"Session output directory must be empty: {sessions}")

    resources = files(__package__)
    binary = blender_binary(resources / "blender")
    extension = Path(str(resources / "extension.zip")).resolve()
    runner = Path(str(resources / "preview_fps_timing_runner.py")).resolve()
    display = Path(str(resources / "xvfb")).resolve()
    extension_digest = hashlib.sha256(extension.read_bytes()).hexdigest()
    sizes, modes, demands = PROFILE_CASES[profile]
    cpu = _cpu_model()
    report = {
        "schema": REPORT_SCHEMA, "target": TARGET, "profile": profile, "run_id": run_id,
        "worker_image": worker_image, "extension_sha256": extension_digest,
        "threads_requested": len(os.sched_getaffinity(0)), "cases": [],
    }
    error = None
    ordinal = 0
    with tempfile.TemporaryDirectory(prefix="pg-preview-fps-") as temporary:
        root = Path(temporary)
        repository = root / "repository"
        package = repository / "perceptual_grade"
        package.mkdir(parents=True)
        with zipfile.ZipFile(extension) as archive:
            archive.extractall(package)
        sequence_count = _source_count(profile)
        sources = {}
        for width, height in sizes:
            sequence_dir = root / f"frames-{width}x{height}"
            first, identity = write_sequence(sequence_dir, width, height, sequence_count)
            calibration = write_calibration(root / f"calibration-{width}x{height}", width, height)
            sources[width, height] = {
                "sequence": str(first), "calibration": str(calibration),
                "source_identity": identity, "frame_count": sequence_count,
            }

        try:
            for width, height in sizes:
                for mode in modes:
                    for fps in demands:
                        for workload in WORKLOADS:
                            options = {
                                **sources[width, height], "width": width, "height": height,
                                "mode": mode, "fps": fps, "workload": workload,
                                "duration": WINDOW_SECONDS[profile], "repository": str(repository),
                                "cpu": cpu, "bank_preparation_samples": BANK_PREPARATION_SAMPLES,
                                "measure_bank_preparation": ordinal == 0,
                            }
                            print(
                                f"Starting {width}x{height} {mode} {fps} FPS {workload}",
                                flush=True,
                            )
                            case = _run_case(
                                args=SimpleNamespace(profile=profile, output_dir=output_dir),
                                binary=binary, runner=runner, display=display,
                                repository=repository, config=options, ordinal=ordinal,
                            )
                            if ordinal == 0 and "bank_preparation" in case:
                                report["bank_preparation"] = case.pop("bank_preparation")
                            report["cases"].append(case)
                            ordinal += 1
        except BaseException as failure:
            error = failure
    if error is not None:
        (output_dir / "failed_report.json").write_text(
            json.dumps({**report, "error": str(error)}, indent=2) + "\n", encoding="utf-8")
        raise error
    preparation = report.get("bank_preparation")
    if preparation is not None:
        evidence = {key: preparation[key] for key in (
            "samples_seconds", "sample_components_seconds", "sample_count",
        )}
        print("Inactive-bank preparation evidence: " + json.dumps(
            evidence, separators=(",", ":")), flush=True)
    write_report(output_dir, report)
    print(f"Wrote {output_dir / 'report.json'} and {output_dir / 'report.md'}")
    return report


def _cpu_model():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown x86_64 CPU"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILE_CASES), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--worker-image", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.profile, args.run_id, args.worker_image, args.output_dir)


if __name__ == "__main__":
    main()
