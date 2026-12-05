"""Measure a native Compositor Viewer at the source image resolution."""

from dataclasses import dataclass
from math import isclose
from time import perf_counter
import traceback

import numpy as np


MODES = {"cpu_full": ("CPU", "FULL"), "gpu_full": ("GPU", "FULL"),
         "gpu_half": ("GPU", "AUTO")}
POLL_SECONDS = .02


@dataclass
class Evaluation:
    requested: float
    started: float | None = None
    completed: tuple[float, float] | None = None
    canceled: int = 0
    error: str | None = None


def _graph(bpy, fixture, workload):
    tree = bpy.data.node_groups.new("Full image benchmark", "CompositorNodeTree")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    source = tree.nodes.new("CompositorNodeImage")
    color = source.outputs["Image"]
    if workload == "grade":
        grade = fixture.grade(tree)
        tree.links.new(color, grade.inputs["Color"])
        color = grade.outputs["Color"]
    elif workload == "precision":
        # A blur allocates intermediate textures. A direct Image-to-Viewer
        # link can alias the full-precision input even in live Auto mode.
        blur = tree.nodes.new("CompositorNodeBlur")
        blur.inputs["Size"].default_value = (3., 3.)
        tree.links.new(color, blur.inputs["Image"])
        color = blur.outputs["Image"]
    output = tree.nodes.new("NodeGroupOutput")
    viewer = tree.nodes.new("CompositorNodeViewer")
    tree.links.new(color, output.inputs["Image"])
    tree.links.new(color, viewer.inputs["Image"])
    tree.nodes.active = viewer
    if workload == "grade":
        fixture.wait_grade(grade)
    return tree, source


def _precision_probe(bpy):
    side = 32
    value = float(np.float32(.31256))
    image = bpy.data.images.new("Compositor precision probe", width=side, height=side,
                                alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "CHANNEL_PACKED"
    image.use_half_precision = False
    rgba = np.empty((side, side, 4), dtype=np.float32)
    rgba[:] = (value, .25, .125, 1.)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    return image, value


def start(bpy, config, fixture, finish):
    """Run one isolated Compositor case, retaining any completed samples on failure."""
    if bpy.app.background:
        raise RuntimeError("Live Compositor timing requires an interactive Blender window")
    scene = bpy.context.scene
    device, precision = MODES[config["mode"]]
    width, height = config["width"], config["height"]
    scene.render.compositor_device = device
    scene.render.compositor_precision = precision
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    bpy.context.preferences.view.show_splash = False
    window = bpy.context.window_manager.windows[0]
    area = next(area for area in window.screen.areas if area.type == "VIEW_3D")
    area.type = "NODE_EDITOR"
    area.ui_type = "CompositorNodeTree"
    space = area.spaces.active
    space.show_backdrop = True

    samples = []
    precision_evidence = None
    active = None

    def on_pre(*_args):
        if active is not None:
            if active.started is not None:
                active.error = "Overlapping compositor evaluations make timing attribution ambiguous"
                return
            active.started = perf_counter()

    def on_post(*_args):
        if active is None:
            return
        if active.started is None:
            active.error = "Compositor completion has no matching evaluation start"
            return
        active.completed = (active.started, perf_counter())
        active.started = None

    def on_cancel(*_args):
        if active is not None:
            active.started = None
            active.canceled += 1

    callbacks = ((bpy.app.handlers.composite_pre, on_pre),
                 (bpy.app.handlers.composite_post, on_post),
                 (bpy.app.handlers.composite_cancel, on_cancel))

    def evaluate(tree, source, image, label):
        nonlocal active
        size = tuple(image.size)
        deadline = perf_counter() + config.get("evaluation_timeout", 300.)
        while bpy.app.is_job_running("COMPOSITE"):
            if perf_counter() >= deadline:
                raise TimeoutError(f"Compositor still busy before {label}")
            yield
        active = Evaluation(perf_counter())
        source.image = image
        if scene.compositing_node_group != tree:
            scene.compositing_node_group = tree
        if space.node_tree != tree:
            space.node_tree = tree
        area.tag_redraw()
        while active.completed is None or bpy.app.is_job_running("COMPOSITE"):
            if active.error:
                raise RuntimeError(active.error)
            if perf_counter() >= deadline:
                raise TimeoutError(f"Compositor did not finish {label} ({active.canceled} canceled)")
            yield
        if active.error:
            raise RuntimeError(active.error)
        started, completed = active.completed
        requested = active.requested
        canceled = active.canceled
        active = None
        actual = (scene.render.compositor_device, scene.render.compositor_precision)
        if actual != (device, precision):
            raise RuntimeError(f"Compositor device or precision changed to {actual}")
        viewer_image = bpy.data.images.get("Viewer Node")
        if (viewer_image is None or viewer_image.type != "COMPOSITING"
                or tuple(viewer_image.size) != size):
            observed = None if viewer_image is None else tuple(viewer_image.size)
            raise RuntimeError(f"Viewer published {observed} for {label}, expected {size}")
        return viewer_image, completed - requested, completed - started, canceled

    def run():
        nonlocal precision_evidence
        probe, value = _precision_probe(bpy)
        probe_tree, source = _graph(bpy, fixture, "precision")
        scene.render.resolution_x = probe.size[0]
        scene.render.resolution_y = probe.size[1]
        viewer, _, _, _ = yield from evaluate(probe_tree, source, probe, "precision probe")
        probe_width, probe_height = probe.size
        center = 4 * (probe_width * (probe_height // 2) + probe_width // 2)
        observed = viewer.pixels[center]
        expected_half = float(np.float16(value))
        precision_evidence = {
            "device": scene.render.compositor_device,
            "precision": scene.render.compositor_precision,
            "input": value, "observed": observed,
            "expected_half": expected_half, "expected_full": value,
        }
        expected = expected_half if precision == "AUTO" else value
        if not isclose(observed, expected, rel_tol=0., abs_tol=2e-6):
            raise RuntimeError(f"Compositor precision probe disagrees with {device}/{precision}: "
                               f"{precision_evidence}")

        tree, source = _graph(bpy, fixture, config["workload"])
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        previous_image = None
        size = width, height
        for index in range(4):
            image = fixture.image(index)
            if tuple(image.size) != size:
                raise RuntimeError(f"Input image has size {tuple(image.size)}, expected {size}")
            viewer, request_seconds, evaluation_seconds, canceled = yield from evaluate(
                tree, source, image, f"sample {index}",
            )
            def pixel_at(x, y):
                offset = 4 * (width * y + x)
                return tuple(viewer.pixels[offset:offset + 4])

            witnesses = fixture.verify(index, size, pixel_at)
            if index == 0:
                bpy.data.node_groups.remove(probe_tree, do_unlink=True)
                bpy.data.images.remove(probe, do_unlink=True)
            samples.append({"index": index, "dimensions": list(size), "witnesses": witnesses,
                            "request_seconds": request_seconds, "evaluation_seconds": evaluation_seconds,
                            "canceled_evaluations": canceled})
            if previous_image is not None and not previous_image.users:
                bpy.data.images.remove(previous_image)
            previous_image = image

    def done(error=None):
        for handlers, callback in callbacks:
            handlers.remove(callback)
        finish(samples, precision_evidence, error)

    measurements = run()

    def tick():
        try:
            next(measurements)
        except StopIteration:
            done()
            return None
        except Exception:
            done(traceback.format_exc())
            return None
        return POLL_SECONDS

    for handlers, callback in callbacks:
        handlers.append(callback)
    bpy.app.timers.register(tick, first_interval=POLL_SECONDS)
