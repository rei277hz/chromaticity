"""Run one full-image timing case inside the packaged Blender distribution."""

import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import addon_utils
import bpy
import gpu
import numpy as np


class Fixture:
    def __init__(self, config, extension, reports):
        self.config = config
        self.nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
        self.runtime = importlib.import_module(extension.__name__ + ".application")._runtime
        self.reports = reports
        self.settings = None
        self.node = None
        self.authored = None
        self.space = self.nodes._working_space()
        if self.space != reports.SPACE:
            raise RuntimeError(f"Unexpected Grade working space {self.space}")
        w, h = config["width"], config["height"]
        self.coordinates = [(w // 8, h // 5), (w // 3, 3 * h // 4),
                            (5 * w // 8, h // 2), (7 * w // 8, h // 3)]

    def wait(self, ready, label):
        deadline = time.monotonic() + 120.
        while not ready():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {label}")
            self.runtime._scheduler_tick()
            time.sleep(.005)

    def grade(self, tree):
        from tools.perceptual_grade.reports.grade_tree_benchmark_runner import (
            _configure_grade, _reference_values,
        )
        grade = self.nodes._make_grade()
        self.authored = _configure_grade(self.nodes, grade, _reference_values())
        node = tree.nodes.new(self.nodes.NODE_TYPES[tree.bl_idname])
        node.pg_grade = grade
        self.settings = self.nodes._grade_settings(grade, self.space)
        self.node = node
        return node

    def wait_grade(self, node):
        self.wait(lambda: self.nodes._node_kernel_current(node), "installed full Grade kernel")

    def image(self, index):
        """Vary the whole field; put four known interior patches in each image."""
        width, height = self.config["width"], self.config["height"]
        x = np.arange(width, dtype=np.float32)[None, :] / width
        y = np.arange(height, dtype=np.float32)[:, None] / height
        gain = 2. ** (index - 1)
        rgba = np.empty((height, width, 4), dtype=np.float32)
        rgba[:, :, 0] = gain * (.001 + 4. * x**3) * (.2 + .8 * y)
        rgba[:, :, 1] = gain * (.002 + 2. * y**2) * (1. - .7 * x)
        rgba[:, :, 2] = gain * (.003 + (1. - x) * (1. - y))
        rgba[:, :, 3] = 1.
        self.inputs = np.asarray(((.04, .05, .06), (.28, .18, .13),
                                  (.19, .40, .27), (1.8, 1.4, 2.)), dtype=np.float32) * gain
        for (px, py), value in zip(self.coordinates, self.inputs):
            rgba[py-2:py+3, px-2:px+3, :3] = value
        image = bpy.data.images.new(f"Rec.2020 HDR input {index}", width=width, height=height,
                                    alpha=True, float_buffer=True)
        image.colorspace_settings.name = self.space
        image.use_half_precision = False
        image.alpha_mode = "CHANNEL_PACKED"
        image.pixels.foreach_set(rgba.ravel())
        image.update()
        return image

    def verify(self, index, size, pixel_at):
        if tuple(size) != (self.config["width"], self.config["height"]):
            raise ValueError(f"Incorrect output dimensions {size}")
        rgb = self.inputs
        if self.node is not None:
            from tools.perceptual_grade.reports.oracle import evaluate_full
            if not self.nodes._node_kernel_current(self.node):
                raise RuntimeError("Grade kernel is no longer current")
            settings = self.settings
            rgb = evaluate_full(rgb, settings.linear, settings.tone, settings.color, self.space)["rgb"]
        witnesses = []
        for (x, y), value in zip(self.coordinates, rgb):
            expected = [*map(float, value), 1.]
            observed = list(map(float, pixel_at(x, y)))
            if not self.reports.witness_matches(self.config["mode"], self.config["workload"],
                                                expected, observed):
                raise ValueError(f"Sample {index} pixel ({x}, {y}): expected {expected}, got {observed}")
            witnesses.append({"xy": [x, y], "expected": expected, "observed": observed})
        return witnesses


def main(config):
    # Keep Blender's bundled Python and NumPy first; add Buck's reference model and runner modules.
    sys.path.extend(config["import_paths"])
    from tools.perceptual_grade.reports import full_image_compositor, full_image_shader
    from tools.perceptual_grade.reports import full_image_timing_report as reports

    if bpy.ops.wm.set_working_color_space(working_space=reports.SPACE) != {"FINISHED"}:
        raise RuntimeError("Could not set the Rec.2020 working space")
    bpy.context.preferences.extensions.repos.new(
        name="Full-image Grade timing", module="pg_image_timing",
        custom_directory=config["repository"],
    )
    extension = importlib.import_module("bl_ext.pg_image_timing.perceptual_grade")
    errors = []
    if addon_utils.enable(extension.__name__, default_set=False,
                          handle_error=errors.append) is not extension or errors:
        raise RuntimeError(f"Failed to enable installed Grade extension: {errors}")
    fixture = Fixture(config, extension, reports)
    fixture.wait(lambda: fixture.runtime.scheduler.phase == "ready"
                 and not fixture.nodes._lifecycle.reset_pending, "startup")
    gpu.init()
    renderer = gpu.platform.renderer_get()
    if "llvmpipe" not in renderer.lower():
        raise RuntimeError(f"Expected llvmpipe, got {renderer}")
    cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
    environment = {
        "renderer": renderer, "gpu_backend": gpu.platform.backend_type_get(),
        "gpu_version": gpu.platform.version_get(), "blender": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu": next(line.split(":", 1)[1].strip() for line in cpu_info if line.startswith("model name")),
        "llvmpipe_threads_requested": os.environ.get("LP_NUM_THREADS"),
    }

    def finish(samples, precision_evidence, error=None):
        case = {k: config[k] for k in ("width", "height", "mode", "workload")}
        case.update(space=fixture.space, environment=environment, grade_settings=fixture.authored,
                    samples=samples, precision_evidence=precision_evidence, error=error)
        Path(config["report"]).write_text(json.dumps(case, allow_nan=False), encoding="utf-8")
        bpy.ops.wm.quit_blender()

    if config["mode"] == "shader":
        finish(full_image_shader.run(bpy, config, fixture), None)
    else:
        full_image_compositor.start(bpy, config, fixture, finish)


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    try:
        main(config)
    except Exception:
        Path(config["report"]).write_text(json.dumps({"error": traceback.format_exc()}))
        raise
