"""Drive the installed extension from Blender's event queue under Xvfb."""

from contextlib import contextmanager
import importlib
import json
import math
from pathlib import Path
import runpy
import sys
from time import perf_counter_ns as now
import traceback
from unittest.mock import patch

import addon_utils
import bpy
import gpu
import numpy as np


MODES = {"linear": "scope", "tone": "input_midtones_ev", "warp": "warp_radial",
         "ring": "warp_center", "output": "compression_reach"}


def wait(condition, description, timeout=45.):
    deadline = now() + timeout * 1e9
    while not condition():
        if now() > deadline:
            raise TimeoutError(f"Timed out waiting for {description}")
        yield .01


def geometry(control, box, nodes, grade):
    """Return the actual handle center and a trajectory in region pixels."""
    ui = nodes.vectorscope_ui
    if control == "tone":
        rect = box["curve"]
        geom = ui.editor.geometry
        tone = nodes._scope_tone_settings(grade)
        model = geom.tone_model(tone)
        x, y = geom.tone_anchor_levels(model)
        origin = geom.curve_point(rect, x[1], y[1], geom.tone_peak_j(tone))
        return origin, lambda t: (rect[2] * (.04 + .105 * t), 0.)
    if control == "output":
        x, y, width, height = box["output_sliders"]["compression_reach"]
        return (x + width, y + height * .25), lambda t: (-width * (.5 + .46 * t), 0.)
    x, y, side, _ = box["scope"]
    center = (x + side * .5, y + side * .5)
    if control == "linear":
        return center, lambda t: (side * .15 * t, side * .08 * t)
    geom = ui.display.warp_geometry
    if control == "ring":
        radius = geom.ring_radii(side, box["scale"])[2]
        return (center[0]+radius, center[1]), lambda t: (side * .105 * t, 0.)
    point = geom.radial_point(nodes._scope_warp_settings(grade), 0)
    origin = center[0] + point[0] * side * .5, center[1] + point[1] * side * .5
    return origin, lambda t: tuple(point * side * (.065 * t - .025))


def witnesses(control, box, state, window, region, origin):
    """Choose fixed 5x5 regions inside the trace and away from moving overlays."""
    def screen(rect, pairs):
        x, y, width, height = rect
        return [[region.x + round(x + u * width), window.height - 1 - region.y - round(y + v * height)]
                for u, v in pairs]

    def occupied(rect, rgba):
        # Sample supported bins across the initial plot, independent of later updates.
        rows, cols = np.nonzero(rgba[..., 3] > 0)
        u, v = (cols + .5) / rgba.shape[1], (rows + .5) / rgba.shape[0]
        safe = (u > .04) & (u < .96) & (v > .04) & (v < .96)
        if control == "ring":
            # Includes the ring's entire horizontal travel and the inactive circles.
            radius = (30 * box["scale"] + 7) / rect[2]
            safe &= np.hypot(np.maximum(0., np.abs(u-.5)-.11), v-.5) > radius
        if control == "warp":
            # The Red axis itself can be almost empty. Sample occupied bins
            # on either side, inside the shortest edge, away from the two
            # adjacent spokes whose directions follow the moving corner.
            angle = math.atan2(origin[1]-rect[1]-rect[3]/2, origin[0]-rect[0]-rect[2]/2)
            offset = np.arccos(np.cos(np.arctan2(v-.5, u-.5)-angle))
            r = np.hypot(u-.5, v-.5)
            safe &= (r < .27) & (offset < math.pi/3)
            safe &= r * np.abs(np.sin(offset-math.pi/6)) * rect[2] > 5 * box["scale"]
        if safe.sum() < 48:
            raise ValueError(f"Insufficient occupied pixels in {control}")
        indices = np.flatnonzero(safe)
        indices = indices[np.argsort(rgba[rows[indices], cols[indices], 3])]
        chosen = indices[np.linspace(len(indices)//2, len(indices)-1, 48, dtype=int)]
        return screen(rect, zip(u[chosen], v[chosen]))

    if control == "tone":
        # The high end of this fixture's histogram changes most. Keep all
        # samples below the spline and away from the moving Midtones handle.
        points = ((u, v) for u in np.linspace(.44, .53, 8) for v in np.linspace(.025, .245, 6))
        return occupied(box["appearance"], state.appearance.rgba) + screen(box["curve"], points)
    if control == "warp":
        return occupied(box["scope"], state.warp[-1])
    if control == "ring":
        return occupied(box["scope"], state.warp[2])
    if control == "output":
        return occupied(box["output"], state.output.rgba)
    return occupied(box["scope"], state.rgba)


@contextmanager
def sample(config, index, points):
    path = Path(config["capture_request"])

    def send(enabled):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(request_id=index, points=points, enabled=enabled)), encoding="utf8")
        tmp.replace(path)

    send(True)
    try:
        yield
    finally:
        send(False)


def current_draw(trial, after, held=None):
    if not trial["draws"]:
        return False
    row = trial["draws"][-1]
    return (row["end"] >= after and row["held"] == held
            and all(name in row for name in trial["plots"])
            and row["status"] == "current"
            and ("appearance" not in trial["plots"] or row["appearance_status"] == "current"))


def drag(config, trials, control, detailed, nodes, grade, window, area, region, observe):
    ui = nodes.vectorscope_ui
    key = ui.editor.key(window, area)
    box = ui.editor.layout(area, region, ui._editors[key])
    origin, offset = geometry(control, box, nodes, grade)

    def send(kind, value, delta=(0., 0.)):
        x = region.x + round(origin[0]+delta[0])
        y = region.y + round(origin[1]+delta[1])
        window.event_simulate(type=kind, value=value, x=x, y=y)

    send("MOUSEMOVE", "NOTHING")
    yield .05
    # A pending dependency update after a reset can revoke the white-target
    # receipt between the timer and press. Retry only a rejected, unedited press.
    for attempt in range(3):
        if control == "linear":
            yield from wait(lambda: ui._runtime.begin_white_drag(
                key, grade, frame=ui.editor.frame_key(window.scene)) is not None, "Linear white target")
        send("LEFTMOUSE", "PRESS")
        yield from wait(lambda: key[0] in ui._interaction.drags, f"{control} press", 8.)
        gesture = ui._interaction.drags[key[0]]
        if gesture.mode == MODES[control]:
            break
        if control != "linear" or gesture.mode != "body" or attempt == 2:
            raise RuntimeError(f"Unexpected {control} control {gesture.mode} at {origin}")
        send("LEFTMOUSE", "RELEASE")
        yield from wait(lambda: key[0] not in ui._interaction.drags, "unused press release")
    plots = ["appearance", "histogram"] if control == "tone" else ["warp" if control == "ring" else control]
    trial = dict(control=control, detailed=detailed, plots=plots, fields=gesture.fields,
                 press_retries=attempt)
    trials.append(trial)
    state = ui._runtime.display_state(key, grade, frame=ui.editor.frame_key(window.scene),
                                      stage=ui._editors[key].stage)
    trial["points"] = witnesses(control, box, state, window, region, origin)
    with observe(nodes, grade, key, trial), sample(config, len(trials)-1, trial["points"]):
        baseline = now()
        area.tag_redraw()
        yield from wait(lambda: current_draw(trial, baseline, 2 if control == "ring" else None),
                        f"{control} baseline")
        yield .1
        start = trial["start"] = now()
        period = round(config["interval_ms"] * 1e6)
        deadline = trial["deadline"] = start + round(config["drag_duration"] * 1e9)
        due = start
        while (stamp := now()) < deadline:
            if stamp < due:
                yield min((due-stamp) / 1e9, .005)
                continue
            # Use elapsed time, never replay a burst of missed input after a slow draw.
            fraction = (stamp-start) / (deadline-start)
            delta = offset(math.cos(fraction * 5 * math.pi))
            trial["moves"].append([due, stamp])
            send("MOUSEMOVE", "NOTHING", delta)
            due = start + ((stamp-start)//period + 1)*period
            yield .001
        trial["release_sent"] = now()
        send("LEFTMOUSE", "RELEASE", delta)
        yield from wait(lambda: key[0] not in ui._interaction.drags, f"{control} release")
        releases = [e for e in trial["events"] if e["kind"] == "LEFTMOUSE" and e["value"] == "RELEASE"]
        if not trial["accepted"] or not releases:
            raise RuntimeError(f"{control} did not yield an edited, completed gesture")
        trial["release"] = releases[-1]["start"]
        yield from wait(lambda: current_draw(trial, trial["release"]), f"{control} settled draw")
        yield .18


def legacy(config, fixture, nodes, grade, window, area, observe, stream):
    """Reproduce the original isolated RNA edits and the 48-edit workload."""
    ui = nodes.vectorscope_ui
    key = ui.editor.key(window, area)
    warmup = 0 if stream else config["warmup"]
    values = fixture["_midtone_values"](nodes, grade, 48 if stream else config["iterations"]+warmup)
    trial = dict(control="tone", detailed=True, plots=["appearance", "histogram"],
                 fields=["input_midtones_ev"], warmup=warmup, stream=stream, assignments=[])
    with observe(nodes, grade, key, trial), patch.object(ui._interaction, "dragging", lambda k: k == key):
        trial["start"] = now()
        for value in values:
            stamp = now()
            trial["assignments"].append(stamp)
            grade.pg_grade.pg_tone.input_midtones_ev = value
            if grade.pg_grade.pg_tone.input_midtones_ev != value:
                raise RuntimeError("Clamped legacy input")
            due = now() + 20_000_000
            while True:
                area.tag_redraw()
                yield .01
                if stream and value != values[-1]:
                    if now() >= due:
                        break
                elif current_draw(trial, stamp) and any(
                    e["stage"] == "publish" and e["derived"] and e["current"]
                    and e["start"] >= stamp and e["producer"] == trial["draws"][-1]["appearance_producer"]
                    for e in trial["timings"]
                ):
                    break
        trial["end"] = now()
    return trial


def run(config, report):
    from tools.perceptual_grade.reports.gizmo_drag_probes import observe

    fixture = runpy.run_path(config["fixture"])
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.edit.use_global_undo = True
    bpy.context.preferences.extensions.repos.new(
        name="Gizmo timing", module="pg_gizmo_timing", custom_directory=config["repository"])
    extension = importlib.import_module("bl_ext.pg_gizmo_timing.perceptual_grade")
    errors = []
    if addon_utils.enable(extension.__name__, default_set=False,
                          handle_error=errors.append) is not extension or errors:
        raise RuntimeError(f"Could not enable the installed Grade {errors}")
    nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
    ui = nodes.vectorscope_ui
    window = bpy.context.window_manager.windows[0]
    window.event_simulate(type="ESC", value="PRESS", x=20, y=20)
    window.event_simulate(type="ESC", value="RELEASE", x=20, y=20)
    workspace = bpy.data.workspaces["Shading"]
    window.workspace = workspace
    yield from wait(lambda: window.workspace == workspace and nodes._scheduler.phase == "ready"
                    and not nodes._lifecycle.reset_pending, "Shading workspace")
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    viewport = next(a for a in window.screen.areas if a.type not in ("VIEW_3D", "NODE_EDITOR"))
    other, = (a for a in window.screen.areas if a.type == "NODE_EDITOR")
    if config["other_editor"] == "text":
        other.type = "TEXT_EDITOR"
        other.spaces.active.text = None
    area.type = "NODE_EDITOR"
    area.ui_type = nodes.SHADER_TREE
    viewport.type = "VIEW_3D"
    viewport.spaces.active.region_3d.view_perspective = "CAMERA"
    viewport.spaces.active.shading.type = config["shading"]
    yield .1
    yield from wait(lambda: not nodes._grade_resources.gate.blocked(), "shader compilation", 75.)
    scene, obj, tree, grade, image = fixture["_create_scene"](nodes)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    space = area.spaces.active
    space.pin = True
    space.shader_type = "OBJECT"
    space.node_tree = tree
    tree.nodes.active = grade
    for node in tree.nodes:
        node.select = node == grade
    if config["with_stack"]:
        fixture["_add_dependent_stack"](nodes, scene, grade, image)
    region = ui.editor.view_regions(area)[0]
    key = ui.editor.key(window, area)
    gpu.init()
    expected = "TEXT_EDITOR" if config["other_editor"] == "text" else "NODE_EDITOR"
    if other.type != expected or (expected == "TEXT_EDITOR" and other.spaces.active.text is not None):
        raise RuntimeError("Unexpected second editor in Shading workspace")
    report.update(blender=bpy.app.version_string, renderer=gpu.platform.renderer_get(),
                  other_editor=config["other_editor"],
                  layout=dict(gizmo=[region.width, region.height], other=[other.width, other.height],
                              viewport=[viewport.width, viewport.height]),
                  shading=viewport.spaces.active.shading.type, trials=[], legacy=[])
    yield from wait(lambda: nodes._node_kernel_current(grade)
                    and nodes._gesture_observer_token(key[0]) is not None, "initial Grade", 90.)
    with bpy.context.temp_override(window=window, area=area, region=region):
        if bpy.ops.perceptual_grade.toggle_vectorscope() != {"FINISHED"}:
            raise RuntimeError("Could not enable the Gizmo")

    def warmed():
        state = ui._runtime.display_state(key, grade, frame=ui.editor.frame_key(scene),
                                          stage=ui._editors[key].stage)
        if state is None:
            return False
        if state.status in {"error", "unavailable"}:
            raise RuntimeError(f"Scope warming failed {state.error}")
        return (state.status == "current" and (ui._editors[key].stage != "TONE" or
                state.appearance_status == "current") and nodes._node_kernel_current(grade))

    def stage(name):
        ui._change_stage(key, name)
        area.tag_redraw()
        yield .1
        yield from wait(warmed, name, 90.)

    yield from stage("TONE")
    # Match the existing isolated-edit benchmark. Its driver is registered
    # after the Gizmo refresh timer, so an RNA edit waits for the next refresh.
    yield None
    if config["shading"] == "MATERIAL":
        for stream in (False, True):
            report["legacy"].append((yield from legacy(config, fixture, nodes, grade, window, area,
                                                        observe, stream)))
        nodes._reset_gizmo_page(key[0], grade, "TONE")
        yield .1
        yield from wait(warmed, "Tone reset")
    for control in ("tone", "linear", "warp", "ring", "output"):
        name = "WARP" if control == "ring" else control.upper()
        yield from stage(name)
        for detailed in ((True,) if config["smoke"] else (True, False, True)):
            if control == "output":
                grade.protection = .45
                yield .1
                yield from wait(warmed, "Protection set")
            yield from drag(config, report["trials"], control, detailed, nodes, grade,
                            window, area, region, observe)
            if not nodes._reset_gizmo_page(key[0], grade, name):
                raise RuntimeError(f"Could not reset {name}")
            yield .1
            yield from wait(warmed, f"{control} reset")
        print("Completed", control, flush=True)


def main():
    config = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
    sys.path.extend(config["import_paths"])
    report = {"completed": False}
    steps = run(config, report)

    def advance():
        try:
            delay = next(steps)
            if delay is None:
                bpy.app.timers.register(advance, first_interval=.1)
            return delay
        except StopIteration:
            report["completed"] = True
        except BaseException as error:
            steps.close()
            report.update(error=str(error), traceback=traceback.format_exc())
            print(report["traceback"], flush=True)
        Path(config["report"]).write_text(json.dumps(report, allow_nan=False), encoding="utf8")
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(lambda: advance(), first_interval=.05)


if __name__ == "__main__":
    main()
