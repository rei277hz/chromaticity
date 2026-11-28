"""Measure warmed Stage 1+2 plots from cached source pixels."""

import importlib
import json
import os
import platform
from pathlib import Path
import sys
import time
import traceback

print("Appearance timing: importing Blender and NumPy", flush=True)
import bpy
import numpy as np


WORKLOADS = (("typical_96x64", 96, 64), ("maximum_512x512", 512, 512))
FIT_VALUES = (-0.5, 0.5)


def _cpu_model():
    path = Path("/proc/cpuinfo")
    if path.is_file():
        for line in path.read_text(encoding="utf8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _source_pixels(width, height):
    rows, columns = np.mgrid[0:height, 0:width]
    x = columns.astype(np.float32) / max(width - 1, 1)
    y = rows.astype(np.float32) / max(height - 1, 1)
    blue = np.mod(0.13 + 0.71 * x + 0.43 * y, 1.0)
    alpha = 0.35 + 0.65 * np.mod(columns * 17 + rows * 31, 257) / 256.0
    return np.ascontiguousarray(np.stack((
        0.01 + 2.2 * x,
        0.015 + 1.7 * y,
        0.02 + 1.3 * blue,
        alpha,
    ), axis=-1), dtype=np.float32)


def _measure(tone_scope, appearance_scope, source, linear, tone):
    started = time.perf_counter()
    appearance = tone_scope.stage2_appearance(source, linear, tone)
    stage2_seconds = time.perf_counter() - started

    started = time.perf_counter()
    histogram = tone_scope.histogram(appearance, tone)
    histogram_seconds = time.perf_counter() - started

    started = time.perf_counter()
    trace = appearance_scope.analyze(appearance, tone_scope.peak_j(tone))
    distribution_seconds = time.perf_counter() - started

    if (appearance.shape != source.shape or histogram.shape != (128,)
            or trace.rgba.shape != (144, 288, 4)):
        raise ArithmeticError("Stage 1+2 plot analysis returned an unexpected shape")
    return {
        "stage2_transform_seconds": stage2_seconds,
        "tone_histogram_seconds": histogram_seconds,
        "appearance_distribution_seconds": distribution_seconds,
        "combined_calculation_seconds": (
            stage2_seconds + histogram_seconds + distribution_seconds
        ),
    }


def main():
    print("Appearance timing: runner started", flush=True)
    config_path = Path(sys.argv[sys.argv.index("--") + 1])
    config = json.loads(config_path.read_text(encoding="utf8"))
    print("Appearance timing: configuration loaded", flush=True)
    output = Path(config["report"])
    report = {
        "schema": 1,
        "completed": False,
        "blender": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "profile": {"warmup_runs": config["warmup"], "measured_runs": config["iterations"]},
        "workloads": [],
    }
    try:
        repository = Path(config["repository"])
        print("Appearance timing: registering extension repository", flush=True)
        bpy.context.preferences.extensions.repos.new(
            name="Perceptual Grade Appearance timing",
            module="pg_appearance_distribution_timing",
            custom_directory=str(repository),
        )
        extension = importlib.import_module(
            "bl_ext.pg_appearance_distribution_timing.perceptual_grade"
        )
        print("Appearance timing: extension imported", flush=True)
        package = extension.__package__
        appearance_scope = importlib.import_module(
            package + ".features.vectorscope.appearance_scope"
        )
        tone_scope = importlib.import_module(
            package + ".features.vectorscope.tone_scope"
        )
        kernel = importlib.import_module(package + ".kernel")
        linear = kernel.prepare_linear(kernel.LinearSettings(), "Linear Rec.709")
        tones = tuple(kernel.ToneSettings(fit=fit) for fit in FIT_VALUES)

        for workload_name, width, height in WORKLOADS:
            print(f"Appearance timing: warming {workload_name}", flush=True)
            source = _source_pixels(width, height)
            for index in range(config["warmup"]):
                _measure(tone_scope, appearance_scope, source, linear,
                         tones[index % len(tones)])
            samples = [
                _measure(tone_scope, appearance_scope, source, linear,
                         tones[index % len(tones)])
                for index in range(config["iterations"])
            ]
            print(f"Appearance timing: measured {workload_name}", flush=True)
            report["workloads"].append({
                "name": workload_name,
                "dimensions": [width, height],
                "cached_samples": width * height,
                "samples": samples,
            })
        report["completed"] = True
    except Exception as error:
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                          encoding="utf8")
        print("Appearance timing: report written, scheduling Blender exit", flush=True)
        window = bpy.context.window
        if window is not None:
            def request_quit():
                print("Appearance timing: quit timer running", flush=True)
                with bpy.context.temp_override(window=window):
                    assert bpy.ops.wm.quit_blender("EXEC_DEFAULT") == {"FINISHED"}
                    window.event_simulate(type="MOUSEMOVE", value="NOTHING", x=640, y=480)
                print("Appearance timing: quit request delivered", flush=True)
                os._exit(0)

            bpy.app.timers.register(request_quit, first_interval=0.1, persistent=True)


if __name__ == "__main__":
    main()
