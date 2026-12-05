"""Read paired Grade outputs from the real live GPU AUTO Compositor."""

import json
from dataclasses import asdict
from pathlib import Path
import sys
import time
import traceback

import bpy


def main(config):
    sys.path.extend(config["import_paths"])
    import gpu
    import numpy as np

    from tools.perceptual_grade.adaptance_quality import report, policy
    from tools.perceptual_grade.reports.hdr_metrics import HDRDisplay
    from tools.perceptual_grade.reports.native import _image

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if bpy.app.background:
        raise RuntimeError("Live AUTO quality requires a Blender window")
    gpu.init()
    renderer = gpu.platform.renderer_get()
    if "llvmpipe" not in renderer.lower():
        raise RuntimeError(f"Expected llvmpipe, got {renderer}")
    scene = bpy.context.scene
    scene.render.compositor_device = "GPU"
    scene.render.compositor_precision = "AUTO"
    window = bpy.context.window_manager.windows[0]
    area = next(area for area in window.screen.areas if area.type == "VIEW_3D")
    area.type = "NODE_EDITOR"
    area.ui_type = "CompositorNodeTree"
    editor = area.spaces.active
    editor.show_backdrop = True
    bpy.context.preferences.view.show_splash = False

    active = None
    completed = False
    canceled = 0
    rows = []
    sources = report.source_identity()
    spaces = ("Linear Rec.2020",) if config["profile"] == "smoke" else report.cases.SPACES
    display = HDRDisplay(spaces=spaces)
    precision = None

    def on_post(*_args):
        nonlocal completed
        if active is not None:
            completed = True

    def on_cancel(*_args):
        nonlocal canceled
        if active is not None:
            canceled += 1

    bpy.app.handlers.composite_post.append(on_post)
    bpy.app.handlers.composite_cancel.append(on_cancel)

    def evaluate(tree, viewer, color, size, label):
        nonlocal active, completed
        deadline = time.monotonic() + 180.
        while bpy.app.is_job_running("COMPOSITE"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Compositor busy before {label}")
            yield .02
        completed = False
        active = label
        tree.links.new(color, viewer.inputs["Image"])
        output = next(node for node in tree.nodes if node.bl_idname == "NodeGroupOutput")
        tree.links.new(color, output.inputs["Image"])
        tree.nodes.active = viewer
        scene.compositing_node_group = tree
        editor.node_tree = tree
        area.tag_redraw()
        while not completed or bpy.app.is_job_running("COMPOSITE"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Live compositor did not finish {label}")
            yield .02
        image = bpy.data.images.get("Viewer Node")
        if image is None or tuple(image.size) != size:
            raise RuntimeError(f"Missing live Viewer readback for {label}")
        values = np.empty(size[0] * size[1] * 4, np.float32)
        image.pixels.foreach_get(values)
        active = None
        return values.reshape(-1, 4)

    def root_tree(name):
        tree = bpy.data.node_groups.new(name, "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        source = tree.nodes.new("CompositorNodeImage")
        viewer = tree.nodes.new("CompositorNodeViewer")
        tree.nodes.new("NodeGroupOutput")
        return tree, source, viewer

    def run():
        nonlocal precision
        side = 32
        value = float(np.float32(.31256))
        scene.render.resolution_x = scene.render.resolution_y = side
        scene.render.resolution_percentage = 100
        pixels = np.full((side * side, 4), (value, .25, .125, 1.), np.float32)
        probe = _image(bpy, "AUTO precision witness", pixels, side, side)
        tree, source, viewer = root_tree("AUTO precision witness")
        source.image = probe
        blur = tree.nodes.new("CompositorNodeBlur")
        blur.inputs["Size"].default_value = (3., 3.)
        tree.links.new(source.outputs["Image"], blur.inputs["Image"])
        observed = yield from evaluate(tree, viewer, blur.outputs["Image"],
                                       (side, side), "precision probe")
        center = side * (side // 2) + side // 2
        half = float(np.float16(value))
        measured = float(observed[center, 0])
        precision = dict(device="GPU", precision="AUTO", input=value,
                         expected_half=half, observed=measured,
                         binary16_verified=abs(measured-half) < .1*abs(value-half))
        if not precision["binary16_verified"]:
            raise RuntimeError(f"Live AUTO did not use half precision: {precision}")
        bpy.data.node_groups.remove(tree, do_unlink=True)
        bpy.data.images.remove(probe)

        for case, space, linear, tone, color, values, prepared, expected in report.prepared_cases(
                spaces, config["profile"] == "smoke", config.get("cases")):
            # Every alpha value is exactly representable in binary16.
            values[:, 3] = (np.arange(len(values)) % 5) * .25
            width = int(np.ceil(np.sqrt(len(values))))
            height = int(np.ceil(len(values)/width))
            padded = np.zeros((width * height, 4), np.float32)
            padded[:len(values)] = values
            scene.render.resolution_x, scene.render.resolution_y = width, height
            scene.render.resolution_percentage = 100
            outputs = []
            for label, builder in (("baseline", report.baseline_builder),
                                   ("candidate", report.CANDIDATE_BUILDER)):
                built = builder(prepared, "CompositorNodeTree")
                tree, source, viewer = root_tree("Live Grade " + label)
                source.image = _image(bpy, "Live quality source " + label, padded, width, height)
                node = tree.nodes.new("CompositorNodeGroup")
                node.node_tree = built.tree
                tree.links.new(source.outputs["Image"], node.inputs["Color"])
                rgba = (yield from evaluate(tree, viewer, node.outputs["Color"],
                                            (width, height), label + " color"))[:len(values)]
                packed = tree.nodes.new("ShaderNodeCombineXYZ")
                for channel, socket in zip(("X", "Y", "Z"),
                                            ("Decode Valid", "Pole Margin", "Saturated")):
                    tree.links.new(node.outputs[socket], packed.inputs[channel])
                diagnostic = (yield from evaluate(tree, viewer, packed.outputs[0],
                                                   (width, height), label + " diagnostics"))[:len(values)]
                outputs.append(dict(rgb=rgba[:, :3], alpha=rgba[:, 3],
                                    valid=diagnostic[:, 0], margin=diagnostic[:, 1],
                                    saturated=diagnostic[:, 2]))
                image = source.image
                bpy.data.node_groups.remove(tree, do_unlink=True)
                built.dispose()
                bpy.data.images.remove(image)
            result = policy.compare_outputs(display, values, expected,
                                             outputs[0], outputs[1], space,
                                             precision=precision['precision'])
            result.update(case=case, space=space, context="compositor_live_auto",
                          local_diagnostics=[], precision=precision,
                          pixels_sha256=report.hashlib.sha256(values.tobytes()).hexdigest(),
                          settings=dict(linear=asdict(linear),
                                        tone=asdict(tone), color=asdict(color)))
            rows.append(result)
            report.write_report(config["output_dir"], "software-gpu-live-auto",
                                config["profile"] == "smoke", rows, display, sources,
                                renderer=renderer, precision=precision, candidate_id="production",
                                complete=False)
            yield .02

    def finish(error=None):
        for handlers, callback in ((bpy.app.handlers.composite_post, on_post),
                                   (bpy.app.handlers.composite_cancel, on_cancel)):
            handlers.remove(callback)
        report.write_report(config["output_dir"], "software-gpu-live-auto",
                            config["profile"] == "smoke", rows, display, sources,
                            renderer=renderer, precision=precision, candidate_id="production",
                            complete=error is None,
                            error=error, canceled_evaluations=canceled)
        bpy.ops.wm.quit_blender()

    work = run()

    def tick():
        try:
            return next(work)
        except StopIteration:
            finish()
        except Exception:
            finish(traceback.format_exc())
        return None

    bpy.app.timers.register(tick)


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    try:
        main(config)
    except Exception:
        Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(config["output_dir"])/"error.txt").write_text(traceback.format_exc())
        raise
