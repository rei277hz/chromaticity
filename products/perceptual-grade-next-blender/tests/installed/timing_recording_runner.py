"""Drive the installed recorder and Linear Gizmo through Blender's GUI."""

import importlib
import json
from pathlib import Path
import runpy
import sys
import traceback

import addon_utils
import bpy


repository, fixture_path, image, output = sys.argv[sys.argv.index("--") + 1:]
output = Path(output)
fixture = runpy.run_path(fixture_path)
wait = fixture["_wait"]
window_region = fixture["_window_region"]
native_event = fixture["_native_event"]
space = fixture["SPACE"]


def areas():
    window = bpy.context.window_manager.windows[0]
    viewport = max((area for area in window.screen.areas if area.type == "VIEW_3D"),
                   key=lambda area: area.width * area.height)
    editor = max((area for area in window.screen.areas if area.type == "NODE_EDITOR"),
                 key=lambda area: area.width * area.height)
    return window, viewport, editor


def operator(name, **kwargs):
    window, _viewport, editor = areas()
    with bpy.context.temp_override(window=window, area=editor, region=window_region(editor)):
        return getattr(bpy.ops.perceptual_grade, name)(**kwargs)


def can_save():
    window, _viewport, editor = areas()
    with bpy.context.temp_override(window=window, area=editor, region=window_region(editor)):
        return bpy.ops.perceptual_grade.save_timing_recording.poll()


def drag_white(nodes, grade, window, viewport, editor, *, cancel=False):
    ui = nodes.vectorscope_ui
    window_key = window.as_pointer()
    region = window_region(editor)
    viewport_region = window_region(viewport)
    controls = nodes._linear_controls(grade.pg_grade)

    def white():
        return float(controls.source_x), float(controls.source_y)

    def scope_current():
        with bpy.context.temp_override(window=window, area=editor, region=region):
            state = ui.display_state(bpy.context)
        return state is not None and state.status == "current" and state.rgba is not None

    yield from wait(lambda: nodes._gesture_observer_token(window_key) is not None,
                    "the native gesture observer")
    native_event(window, "MOUSEMOVE", "NOTHING",
                 (viewport_region.x + viewport_region.width // 2,
                  viewport_region.y + viewport_region.height // 2))
    yield .1
    assert operator("start_timing_recording") == {"FINISHED"}
    assert operator("toggle_vectorscope") == {"FINISHED"}
    yield from wait(scope_current, "the Linear Gizmo scope")
    layout = ui.editor.layout(editor, region, ui._editors[ui.editor.key(window, editor)])
    x, y, side, *_ = layout["scope"]
    origin = (round(region.x + x + side / 2), round(region.y + y + side / 2))
    native_event(window, "MOUSEMOVE", "NOTHING", origin)
    yield .05
    native_event(window, "LEFTMOUSE", "PRESS", origin)

    def pressed():
        drag = ui._interaction.drags.get(window_key)
        return drag is not None and drag.mode == "scope" and drag.white is not None

    yield from wait(pressed, "the native Gizmo press", timeout=8.)
    before = white()
    moved = (origin[0] + round(side * .18), origin[1] + round(side * .14))
    native_event(window, "MOUSEMOVE", "NOTHING", moved)
    yield from wait(lambda: white() != before, "the native white-point edit")
    edited = white()
    if cancel:
        native_event(window, "ESC", "PRESS", moved)
        native_event(window, "ESC", "RELEASE", moved)
    native_event(window, "LEFTMOUSE", "RELEASE", moved)
    yield from wait(lambda: window_key not in ui._interaction.drags, "the native Gizmo release")
    assert white() == (before if cancel else edited)
    yield from wait(lambda: nodes._node_kernel_current(grade), "the final Grade publication")
    yield .15
    name = "cancel.json" if cancel else "drag.json"
    assert operator("stop_save_timing_recording", filepath=str(output / name)) == {"FINISHED"}
    assert not can_save()
    assert operator("toggle_vectorscope") == {"FINISHED"}
    return edited


def retry_save():
    assert operator("start_timing_recording") == {"FINISHED"}
    blocker = output / "not-a-directory"
    blocker.write_text("preserve", encoding="utf8")
    try:
        failed = operator("stop_save_timing_recording", filepath=str(blocker / "recording.json"))
    except RuntimeError:
        failed = {"CANCELLED"}
    assert failed == {"CANCELLED"} and can_save()
    assert blocker.read_text(encoding="utf8") == "preserve"
    assert operator("save_timing_recording", filepath=str(output / "retry.json")) == {"FINISHED"}
    assert not can_save()


def compositor_playback(nodes, window, editor, image_path, output, status):
    scene = bpy.context.scene
    source_image = bpy.data.images.load(image_path, check_existing=True)
    source_image.colorspace_settings.name = "Non-Color"
    source_image.pack()

    root = bpy.data.node_groups.new("Timing Recording Compositor", nodes.COMPOSITOR_TREE)
    root.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    source = root.nodes.new("CompositorNodeImage")
    source.image = source_image
    grade_node = nodes.create_node(root)
    grade_node.pg_grade = nodes._make_grade()
    yield from wait(lambda: nodes._node_kernel_current(grade_node),
                    "the compositor Grade kernel")
    viewer = root.nodes.new("CompositorNodeViewer")
    output_node = root.nodes.new("NodeGroupOutput")
    root.links.new(source.outputs["Image"], grade_node.inputs["Color"])
    root.links.new(grade_node.outputs["Color"], viewer.inputs["Image"])
    root.links.new(grade_node.outputs["Color"], output_node.inputs["Image"])
    root.nodes.active = grade_node
    grade_node.select = True
    scene.compositing_node_group = root
    scene.render.use_compositing = True
    scene.render.resolution_x = 320
    scene.render.resolution_y = 180
    scene.render.resolution_percentage = 100
    scene.frame_end = max(scene.frame_end, scene.frame_current + 120)

    editor.ui_type = "CompositorNodeTree"
    editor.spaces.active.node_tree = root
    editor.spaces.active.show_backdrop = True
    editor.spaces.active.show_region_ui = True

    def capture(name):
        assert operator("start_timing_recording") == {"FINISHED"}
        with bpy.context.temp_override(window=window, area=editor,
                                       region=window_region(editor)):
            bpy.ops.screen.animation_play()
        yield .5
        with bpy.context.temp_override(window=window, area=editor,
                                       region=window_region(editor)):
            if bpy.context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
        editor.spaces.active.show_backdrop = False
        yield from wait(lambda: not nodes._grade_resources.gate.blocked(),
                        "the native compositor evaluation to finish")
        for _ in range(3):
            scene.frame_set(scene.frame_current + 1)
            yield .05
        with bpy.context.temp_override(window=window):
            assert bpy.ops.render.render(write_still=False) == {"FINISHED"}
        yield from wait(lambda: not nodes._grade_resources.gate.blocked(),
                        "the compositor render to finish")
        path = str(output / name)
        assert operator("stop_save_timing_recording", filepath=path) == {"FINISHED"}
        return json.loads(Path(path).read_text(encoding="utf8"))

    yield from capture("compositor-live.json")
    yield from wait(lambda: not nodes._grade_resources.gate.blocked(),
                    "the compositor publication gate")
    editor.spaces.active.show_backdrop = False
    yield from wait(lambda: not nodes._grade_resources.gate.blocked(),
                    "the compositor backdrop to stop evaluating")

    bake_image = source_image.copy()
    bake_image.name = "Timing Recording Bake"
    bake_image.pack()
    bake_image.colorspace_settings.name = "Non-Color"
    bake_image.alpha_mode = "CHANNEL_PACKED"
    bake_image["_pg_next_bake_schema"] = 2
    bake_image["_pg_next_bake_domain"] = "COMPOSITOR"
    bake_image["_pg_next_bake_operation"] = "timing-fixture"
    bake_image["_pg_next_bake_width"] = int(bake_image.size[0])
    bake_image["_pg_next_bake_height"] = int(bake_image.size[1])
    grade_node.pg_bake_image = bake_image
    assert nodes._bake.image_valid(grade_node)
    grade_node.pg_use_bake = True
    assert grade_node.pg_use_bake
    editor.spaces.active.show_backdrop = True

    yield from capture("compositor-baked.json")
    status["compositor_recordings"] = True


def run(status):
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.edit.use_global_undo = True
    assert bpy.ops.wm.set_working_color_space(working_space=space) == {"FINISHED"}
    bpy.context.preferences.extensions.repos.new(
        name="Timing Recording test", module="pg_timing_recording", custom_directory=repository,
    )
    extension = importlib.import_module("bl_ext.pg_timing_recording.perceptual_grade")
    errors = []
    assert addon_utils.enable(extension.__name__, default_set=True,
                             handle_error=errors.append) is extension and not errors, errors
    nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
    yield from wait(lambda: nodes._scheduler.phase == "ready" and not nodes._lifecycle.reset_pending,
                    "installed Grade startup")
    window = bpy.context.window_manager.windows[0]
    native_event(window, "ESC", "PRESS", (20, 20))
    native_event(window, "ESC", "RELEASE", (20, 20))
    workspace = bpy.data.workspaces["Shading"]
    window.workspace = workspace
    yield from wait(lambda: window.workspace == workspace, "the Shading workspace")
    window, viewport, editor = areas()
    grade, _height = fixture["_make_fixture"](window, viewport, editor, nodes, image, size=(320, 180))
    yield from wait(lambda: nodes._node_kernel_current(grade), "the initial Grade publication")

    status["final_white"] = yield from drag_white(nodes, grade, window, viewport, editor)
    status["canceled_white"] = yield from drag_white(nodes, grade, window, viewport, editor,
                                                    cancel=True)
    retry_save()

    yield from compositor_playback(nodes, window, editor, image, output, status)

    blend = str(output / "scene.blend")
    assert bpy.ops.wm.save_as_mainfile(filepath=blend, check_existing=False) == {"FINISHED"}
    assert operator("start_timing_recording") == {"FINISHED"}
    assert bpy.ops.wm.open_mainfile(filepath=blend, load_ui=True) == {"FINISHED"}
    yield from wait(can_save, "the recording to stop when the file loads")
    assert operator("save_timing_recording", filepath=str(output / "load.json")) == {"FINISHED"}
    assert not can_save()

    yield from wait(lambda: not nodes._lifecycle.reset_pending, "Grade recovery after file load")
    assert operator("start_timing_recording") == {"FINISHED"}
    addon_utils.disable(extension.__name__, default_set=True, handle_error=errors.append)
    assert not errors and not hasattr(bpy.types, "PG_OT_start_timing_recording"), errors
    assert addon_utils.enable(extension.__name__, default_set=True,
                             handle_error=errors.append) is extension and not errors, errors
    assert can_save()
    assert operator("save_timing_recording", filepath=str(output / "disabled.json")) == {"FINISHED"}
    assert not can_save()


def main():
    status = {"passed": False}
    steps = run(status)

    def advance():
        try:
            return next(steps)
        except StopIteration:
            status["passed"] = True
        except Exception:
            status["error"] = traceback.format_exc()
        (output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf8")
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(advance, first_interval=.05, persistent=True)


if __name__ == "__main__":
    main()
