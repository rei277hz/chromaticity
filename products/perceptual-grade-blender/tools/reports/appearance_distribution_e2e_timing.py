"""Measure warmed end-to-end Appearance Distribution updates in Blender."""

from importlib.resources import files
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import zipfile

from .appearance_distribution_e2e_timing_report import summarize_drag, validate_profile, write_report
from .stack_lut_timing import blender_binary, software_display


TARGET = "//products/perceptual-grade-blender/tools/reports:appearance_distribution_e2e_timing"
SCENARIOS = (("grade_only", False), ("grade_with_dependent_stack", True))


def _failure_details(output, report=None):
    details = []
    if report is not None:
        details.extend(str(report[key]) for key in ("error", "traceback") if report.get(key))
    for log in sorted(output.glob("native-*.log")):
        details.append(f"Native Blender log {log.name}:\n" +
                       log.read_text(encoding="utf8", errors="replace")[-12000:])
    return "\n".join(details)


def _run_scenario(binary, runner, fixture, extension, output, args, name, with_stack):
    with tempfile.TemporaryDirectory(prefix="pg-appearance-e2e-") as temporary:
        root = Path(temporary)
        repository = root / "repository"
        package = repository / "perceptual_grade"
        package.mkdir(parents=True)
        with zipfile.ZipFile(extension) as archive:
            archive.extractall(package)
        configuration = root / "configuration.json"
        result_path = root / "worker-report.json"
        configuration.write_text(json.dumps({
            "repository": str(repository),
            "report": str(result_path),
            "scenario": name,
            "with_stack": with_stack,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "timeout": args.timeout,
        }, indent=2) + "\n", encoding="utf8")
        command = [str(binary), "--factory-startup", "--disable-autoexec",
                   "--enable-event-simulate", "--window-geometry", "0", "0", "1280", "960",
                   "--python-exit-code", "1", "--python", str(runner), "--",
                   str(configuration)]
        with software_display(fixture, root) as env:
            env.update(BLENDER_USER_CONFIG=str(root / "config"),
                       BLENDER_USER_EXTENSIONS=str(root / "extensions"))
            log_path = output / f"native-{name}.log"
            with log_path.open("w", encoding="utf8") as log:
                process = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired as error:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                    raise RuntimeError(
                        f"Blender {name} scenario exceeded {args.timeout:.0f}s\n"
                        + _failure_details(output)
                    ) from error
        if not result_path.is_file():
            raise RuntimeError(f"Blender {name} scenario produced no report (exit {code})\n" +
                               _failure_details(output))
        report = json.loads(result_path.read_text(encoding="utf8"))
        if code or not report.get("completed"):
            raise RuntimeError(f"Blender {name} scenario failed (exit {code})\n" +
                               _failure_details(output, report))
        report["continuous_drag"] = summarize_drag(report["continuous_drag"])
        (output / f"worker-{name}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8",
        )
        return report


def run(args):
    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "amd64"):
        raise RuntimeError("Appearance Distribution timing requires Linux x86_64")
    resources = files(__package__)
    binary = blender_binary(resources / "blender")
    extension = Path(str(resources / "extension.zip")).resolve()
    runner = Path(str(resources / "appearance_distribution_e2e_timing_runner.py")).resolve()
    fixture = Path(str(resources / "xvfb")).resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    reports = [
        _run_scenario(binary, runner, fixture, extension, output, args, name, with_stack)
        for name, with_stack in SCENARIOS
    ]
    report = {
        "schema": 1,
        "completed": True,
        "target": TARGET,
        "blender": reports[0]["blender"],
        "blender_build": reports[0]["blender_build"],
        "gpu": reports[0]["gpu"],
        "profile": {"warmup_runs": args.warmup, "measured_runs": args.iterations},
        "scenarios": [
            {**item["scenario"], "source_capture": item["source_capture"],
             "samples": item["samples"]}
            for item in reports
        ],
        "continuous_drag": {
            item["scenario"]["name"]: item["continuous_drag"]
            for item in reports
        },
    }
    write_report(output, report)
    print(f"Wrote {output / 'report.json'} and {output / 'report.md'}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600.)
    args = parser.parse_args(argv)
    try:
        validate_profile(args.iterations, args.warmup, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    run(args)


if __name__ == "__main__":
    main()
