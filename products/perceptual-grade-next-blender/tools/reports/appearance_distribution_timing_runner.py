"""Native Blender worker for warmed Appearance Distribution calculations."""

import importlib
import json
import os
import platform
from pathlib import Path
import sys
import time
import traceback

print("Appearance timing: importing Blender GPU and NumPy", flush=True)
import bpy
import gpu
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


def _appearance_pixels(width, height):
    rows, columns = np.mgrid[0:height, 0:width]
    x = columns.astype(np.float32) / max(width - 1, 1)
    y = rows.astype(np.float32) / max(height - 1, 1)
    hue = 2.0 * np.pi * np.mod(0.61 * x + 0.39 * y, 1.0)
    chroma = 1.0 + 34.0 * np.mod(0.23 + 0.59 * x + 0.37 * y, 1.0)
    alpha = 0.35 + 0.65 * np.mod(columns * 17 + rows * 31, 257) / 256.0
    lightness = 0.5 + 450.0 * np.mod(0.17 + 0.53 * x + 0.47 * y, 1.0)
    return np.ascontiguousarray(np.stack((
        lightness,
        chroma * np.cos(hue),
        chroma * np.sin(hue),
        alpha,
    ), axis=-1), dtype=np.float32)


def _parameter_bank(bpy, parameters_module, prepared_module, fit):
    prepared = prepared_module.prepare(
        tone=prepared_module.ToneSettings(fit=fit), full_fields=True,
    )
    parameters = parameters_module.prepare_parameters(prepared)
    images = {}
    signatures = {}
    for role in parameters_module.PARAMETER_ROLES:
        pixels = parameters.roles[role]
        image = bpy.data.images.new(
            f"Appearance timing {role} fit {fit}",
            width=pixels.shape[1], height=pixels.shape[0],
            alpha=True, float_buffer=True,
        )
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"
        image.use_half_precision = False
        image.file_format = "OPEN_EXR"
        image.pixels.foreach_set(pixels.reshape(-1))
        image.update()
        image.pack()
        if image.packed_file is None or image.is_dirty:
            raise RuntimeError("Could not pack benchmark Grade role image: " + role)
        signature = parameters_module.parameter_content_signature(pixels)
        image[parameters_module.PARAMETER_CONTENT_SIGNATURE] = signature
        images[role] = image
        signatures[role] = signature
    parameters_module.bind_parameter_bank(images, signatures)
    return images, tuple(images.values())


def _measure(preview, appearance_scope, source, final_appearance, bank, receipt, peak_j):
    started = time.perf_counter()
    graded = preview.evaluate(source, bank, input_receipt=receipt)
    evaluation_seconds = time.perf_counter() - started

    started = time.perf_counter()
    preview_trace = appearance_scope.analyze(graded, peak_j)
    analysis_seconds = time.perf_counter() - started

    started = time.perf_counter()
    exact_trace = appearance_scope.analyze(final_appearance, peak_j)
    exact_seconds = time.perf_counter() - started
    if preview_trace.rgba.shape != (144, 288, 4) or exact_trace.rgba.shape != (144, 288, 4):
        raise ArithmeticError("Appearance analysis returned an unexpected trace shape")
    return {
        "preview_evaluation_seconds": evaluation_seconds,
        "preview_analysis_seconds": analysis_seconds,
        "preview_calculation_seconds": evaluation_seconds + analysis_seconds,
        "exact_analysis_seconds": exact_seconds,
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
        "gpu": {},
        "profile": {"warmup_runs": config["warmup"], "measured_runs": config["iterations"]},
        "workloads": [],
    }
    preview = None
    created_images = []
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
        preview_module = importlib.import_module(
            package + ".features.vectorscope.appearance_preview"
        )
        appearance_scope = importlib.import_module(
            package + ".features.vectorscope.appearance_scope"
        )
        prepared_module = importlib.import_module(package + ".kernel")
        parameters_module = importlib.import_module(package + ".kernel.stage2_parameters")
        preview = preview_module.AppearancePreview()
        print("Appearance timing: warming preview shader", flush=True)
        preview.warm()
        report["gpu"] = {
            "backend": gpu.platform.backend_type_get(),
            "renderer": gpu.platform.renderer_get(),
            "vendor": gpu.platform.vendor_get(),
            "version": gpu.platform.version_get(),
        }
        print("Appearance timing: preview shader warm", flush=True)
        banks = []
        for fit in FIT_VALUES:
            print(f"Appearance timing: preparing Grade bank fit={fit}", flush=True)
            bank, images = _parameter_bank(
                bpy, parameters_module, prepared_module, fit,
            )
            banks.append(bank)
            created_images.extend(images)
        peak_j = importlib.import_module(
            package + ".features.vectorscope.tone_scope"
        ).peak_j(prepared_module.ToneSettings())

        for workload_name, width, height in WORKLOADS:
            print(f"Appearance timing: warming {workload_name}", flush=True)
            source = _source_pixels(width, height)
            final_appearance = _appearance_pixels(width, height)
            preview_samples = min(width * height, preview_module.MAX_SAMPLES)
            receipt = f"appearance-benchmark:{workload_name}"
            for index in range(config["warmup"]):
                _measure(preview, appearance_scope, source, final_appearance,
                         banks[index % len(banks)], receipt, peak_j)
            samples = [
                _measure(preview, appearance_scope, source, final_appearance,
                         banks[index % len(banks)], receipt, peak_j)
                for index in range(config["iterations"])
            ]
            print(f"Appearance timing: measured {workload_name}", flush=True)
            report["workloads"].append({
                "name": workload_name,
                "dimensions": [width, height],
                "preview_samples": preview_samples,
                "samples": samples,
            })
        report["completed"] = True
    except Exception as error:
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    finally:
        if preview is not None:
            preview.close()
        for image in created_images:
            if image.users == 0:
                bpy.data.images.remove(image, do_unlink=True)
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
