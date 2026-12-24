"""Run the installed Grade image timing matrix sequentially on a Buck worker."""

import argparse
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

from .full_image_timing_report import MODES, SIZES, SMOKE_SIZE, WORKLOADS, write_report
from .stack_lut_timing import blender_binary, software_display


def _failure(directory, detail):
    log_path = directory / "blender.log"
    with log_path.open("rb") as log:
        log.seek(max(0, log_path.stat().st_size - 32768))
        tail = log.read().decode("utf-8", errors="replace")
    return RuntimeError(f"{directory.name}: {detail}\nBlender log tail:\n{tail}")


def _run_case(binary, runner, fixture, repository, directory, config, threads, timeout):
    result_path = directory / "case.json"
    configuration = directory / "configuration.json"
    config = {
        **config, "directory": str(directory), "repository": str(repository),
        "report": str(result_path), "threads": threads,
        "import_paths": [str(Path(entry).resolve()) for entry in sys.path
                         if entry and Path(entry).is_dir()],
    }
    configuration.write_text(json.dumps(config), encoding="utf-8")
    with software_display(fixture, directory) as env:
        env.update(
            BLENDER_USER_CONFIG=str(directory / "config"),
            BLENDER_USER_EXTENSIONS=str(directory / "extensions"),
            XDG_CACHE_HOME=str(directory / "cache"),
            MESA_SHADER_CACHE_DIR=str(directory / "mesa-cache"),
            LP_NUM_THREADS=str(threads),
        )
        command = [
            str(binary), "--factory-startup", "--disable-autoexec", "--gpu-backend", "opengl",
            "--threads", str(threads), "--window-geometry", "0", "0", "1280", "960",
            "--python-exit-code", "1", "--python", str(runner), "--", str(configuration),
        ]
        with (directory / "blender.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise _failure(directory, f"Blender exceeded {timeout} seconds") from error
    if not result_path.is_file():
        raise _failure(directory, f"Blender exited with status {status} without a case report")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise _failure(directory, f"Invalid Blender report: {error}") from error
    if status or result.get("error") is not None:
        raise _failure(directory, f"Blender exited with status {status}: {result.get('error')}")
    if any(result.get(key) != config[key] for key in ("width", "height", "mode", "workload")):
        raise _failure(directory, "Blender report does not match the requested case")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--worker-image", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    resources = files(__package__)
    binary = blender_binary(resources / "timing_blender")
    runner = Path(str(resources / "full_image_timing_runner.py")).resolve()
    extension = Path(str(resources / "timing_extension.zip")).resolve()
    fixture = Path(str(resources / "timing_xvfb")).resolve()
    threads = len(os.sched_getaffinity(0))
    sizes = SIZES if args.profile == "full" else (SMOKE_SIZE,)
    report = {
        "schema": 1, "profile": args.profile, "run_id": args.run_id,
        "worker_image": args.worker_image, "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "threads_requested": threads, "cases": [],
    }
    with tempfile.TemporaryDirectory(prefix="pg-full-image-") as tmp:
        root = Path(tmp).resolve()
        repository = root / "repository"
        with zipfile.ZipFile(extension) as archive:
            archive.extractall(repository / "perceptual_grade")
        for width, height in sizes:
            for mode in MODES:
                for workload in WORKLOADS:
                    case = f"{width}x{height}-{mode}-{workload}"
                    print(f"Starting {case} with {threads} worker CPUs", flush=True)
                    start = time.monotonic()
                    config = {"width": width, "height": height, "mode": mode, "workload": workload}
                    with tempfile.TemporaryDirectory(prefix=case + "-", dir=root) as session:
                        result = _run_case(binary, runner, fixture, repository, Path(session), config, threads,
                                           timeout=300 if args.profile == "smoke" else 3600)
                    report["cases"].append(result)
                    print(f"Completed {case} in {time.monotonic() - start:.1f} seconds", flush=True)
    write_report(args.output_dir, report)


if __name__ == "__main__":
    main()
