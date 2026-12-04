"""Observe native Timeline playback through an installed Grade preview."""

import asyncio
import importlib
import json
import numpy as np
import os
from pathlib import Path
import sys
import time
import traceback
from dataclasses import asdict, replace
from typing import NamedTuple

import addon_utils
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Quaternion, Vector


def _wait(condition, label, timeout=120., runtime=None):
    deadline = time.monotonic() + timeout
    while not (ready := condition()):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {label}")
        if runtime is not None:
            runtime._scheduler_tick()
        yield .02
    return ready


def _region(area):
    return next(region for region in area.regions if region.type == "WINDOW")


def _load_image(path, space):
    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.name = space
    image.use_half_precision = False
    return image


class _BankSettingsVariation(NamedTuple):
    fit: float
    peak_nits: int
    anchor_scale: float
    exposure_offset: float
    adaptance_offset: float
    chroma_offset: float
    hue_offset: float
    scale_offset: float
    half_saturation: float


_BANK_SETTINGS_VARIATIONS = (
    _BankSettingsVariation(-1.5, 500, 0.50, -0.25, -0.10, -0.25, -0.10, -0.10, 0.15),
    _BankSettingsVariation(-0.75, 1000, 0.75, 0.25, 0.10, 0.25, 0.10, 0.10, 0.25),
    _BankSettingsVariation(0.0, 2000, 1.25, -0.125, 0.20, 0.50, -0.20, -0.20, 0.35),
    _BankSettingsVariation(0.75, 4000, 2.0, 0.125, -0.20, -0.50, 0.20, 0.20, 0.45),
    _BankSettingsVariation(1.5, 1000, 0.65, 0.0, 0.30, 0.75, 0.15, 0.15, 0.55),
)


def _clamped_rows(rows, offset, limit):
    return tuple(tuple(max(-limit, min(limit, value + offset)) for value in row)
                 for row in rows)


def _bank_settings(settings, sample_index, resolve_settings, anchor_limits):
    variation = _BANK_SETTINGS_VARIATIONS[sample_index]
    anchors = tuple(
        max(low, min(high, variation.anchor_scale * value))
        for value, (low, high) in zip(settings.tone.input_nits, anchor_limits)
    )
    linear = replace(
        settings.linear,
        exposure=max(-6., min(6., settings.linear.exposure + variation.exposure_offset)),
    )
    tone = replace(settings.tone, input_nits=anchors,
                   fit=variation.fit, peak_nits=variation.peak_nits)
    web = replace(
        settings.color.web,
        log_chroma=_clamped_rows(
            settings.color.web.log_chroma, variation.chroma_offset, 16.),
        hue_degrees=_clamped_rows(
            settings.color.web.hue_degrees, variation.hue_offset, 360.),
        log_scale=_clamped_rows(
            settings.color.web.log_scale, variation.scale_offset, 8.),
    )
    color = replace(
        settings.color,
        adaptance=_clamped_rows(
            settings.color.adaptance, variation.adaptance_offset, 100.),
        adaptance_half_saturation=variation.half_saturation,
        web=web,
    )
    return resolve_settings(replace(settings, linear=linear, tone=tone, color=color))


def _restore_candidate_bank(parameter_module, resources_module, resource,
                            active_bank, candidate_bank):
    source = resource.banks[active_bank]
    target = resource.banks[candidate_bank]
    source_images = parameter_module.parameter_bank_images(source)
    target_images = parameter_module.parameter_bank_images(target)
    if not parameter_module.parameter_bundle_receipt_matches(source):
        raise RuntimeError("Active bank does not have a valid published bundle receipt")
    signatures = {}
    for role in parameter_module.PARAMETER_ROLES:
        source_image = source_images[role]
        target_image = target_images[role]
        signature = source_image.get(parameter_module.PARAMETER_CONTENT_SIGNATURE)
        if not parameter_module.parameter_image_matches(
                source_image, signature, bundle=False):
            raise RuntimeError(f"Active bank has no valid {role} payload to restore")
        if tuple(source_image.size) != tuple(target_image.size):
            raise RuntimeError(f"Candidate bank has an invalid {role} image shape during restore")
        pixels = np.empty(len(source_image.pixels), dtype=np.float32)
        source_image.pixels.foreach_get(pixels)
        target_image.pixels.foreach_set(pixels)
        target_image.update()
        target_image.pack()
        if target_image.packed_file is None or target_image.is_dirty:
            raise RuntimeError(f"Candidate bank {role} image did not restore cleanly")
        target_image[parameter_module.PARAMETER_CONTENT_SIGNATURE] = signature
        signatures[role] = signature

    parameter_module.set_parameter_bundle_signature(target, signatures)
    target[resources_module.SIGNATURE] = source[resources_module.SIGNATURE]
    if (not parameter_module.parameter_bundle_receipt_matches(target)
            or any(not parameter_module.parameter_image_matches(
                target_images[role], signatures[role], bundle=False)
                   for role in parameter_module.PARAMETER_ROLES)):
        raise RuntimeError("Candidate bank did not restore to the active published snapshot")


def _prepare_candidate_bank(nodes, grade, settings_description, sample_count):
    """Measure complete numerical preparation and one packed inactive bank."""
    extension_package = nodes.__name__.split(".features.grade.host", 1)[0]
    parameter_module = importlib.import_module(extension_package + ".kernel.stage2_parameters")
    bindings = importlib.import_module(extension_package + ".kernel.stage2_bindings")
    resources_module = importlib.import_module(extension_package + ".features.grade.resources")
    preparation = importlib.import_module(extension_package + ".features.grade.preparation")
    color_resolution = importlib.import_module(extension_package + ".kernel.color_resolution")
    tone_ui = importlib.import_module(extension_package + ".kernel.tone_ui")
    parameter_roles = parameter_module.PARAMETER_ROLES
    parameter_role_shapes = parameter_module.PARAMETER_ROLE_SHAPES
    parameter_content_signature = parameter_module.parameter_content_signature
    resources = nodes._grade_resources
    color_preparation = importlib.import_module(extension_package + ".kernel.color_prepare")
    previous_prepare_tone = preparation.prepare_tone
    previous_prepare_color = preparation.prepare_color
    previous_prepare_parameters = preparation.prepare_parameters
    previous_color_parameters = color_preparation._prepare_color_parameters
    previous_color_tables = color_preparation._prepare_tables
    previous_web_chart_lookup = color_preparation._web_chart_lookup
    previous_generate_field = color_preparation._generate_field
    report = {
        "grade_settings": settings_description,
        "sample_settings": [],
        "sample_signatures": [],
        "samples_seconds": [],
        "sample_components_seconds": [],
        "sample_count": sample_count,
        "roles": list(parameter_roles),
        "included_components": [
            "grade_settings_snapshot", "numerical_preparation", "all_role_payloads",
            "helper_image_writes", "image_packing", "signatures", "verification",
        ],
        "excluded_components": [
            "scheduler", "kernel_rebuild", "selector_delivery", "candidate_restore",
        ],
    }
    preparer = nodes._grade_preparer
    if preparer is None or resources is None:
        raise RuntimeError("Grade preparation service is unavailable for bank timing")
    resource = resources.resource(grade, nodes._working_space())
    if resource.banks is None or not resource.trees:
        raise RuntimeError("Grade resource has no published parameter banks")
    active_bank = resource.active_bank
    candidate_bank = resource.candidate_bank
    if (candidate_bank not in (0, 1) or active_bank not in (0, 1)
            or candidate_bank == active_bank):
        raise RuntimeError("Grade resource has no inactive fixed candidate bank")

    if sample_count != len(_BANK_SETTINGS_VARIATIONS):
        raise ValueError("Bank preparation profile must define every deterministic setting sample")

    for sample_index in range(sample_count):
        components = {}
        previous_timing = preparer.on_timing

        def record_component(_signature, name, component_started, component_finished):
            components[name] = component_finished - component_started
            if previous_timing is not None:
                previous_timing(_signature, name, component_started, component_finished)

        preparer.on_timing = record_component

        def time_preparation(name, prepare):
            def measured(*args, **kwargs):
                phase_started = time.perf_counter()
                try:
                    return prepare(*args, **kwargs)
                finally:
                    components[name] = time.perf_counter() - phase_started
            return measured

        preparation.prepare_tone = time_preparation("tone_table", previous_prepare_tone)
        preparation.prepare_color = time_preparation("color_tables", previous_prepare_color)
        preparation.prepare_parameters = time_preparation(
            "parameter_assembly", previous_prepare_parameters)

        color_preparation._prepare_color_parameters = time_preparation(
            "color_parameters", previous_color_parameters)

        def timed_color_tables(prepared, *, builder=previous_generate_field, previous=None):
            color_preparation._web_chart_lookup = time_preparation(
                "web_chart_lookup", previous_web_chart_lookup)

            def timed_field(name, *args, **kwargs):
                return time_preparation("field_" + name, previous_generate_field)(
                    name, *args, **kwargs)

            return previous_color_tables(prepared, builder=timed_field, previous=previous)

        color_preparation._prepare_tables = timed_color_tables
        started = time.perf_counter()
        try:
            settings = _bank_settings(
                nodes._settings_for_node(grade, nodes._working_space()), sample_index,
                color_resolution.resolve_settings, tone_ui.TONE_LIMITS,
            )
            report["sample_settings"].append(asdict(settings))
            signature = preparation.preparation_signature(settings)
            report["sample_signatures"].append(signature)
            prepared = asyncio.run(preparer.prepare(settings))
            prepared_parameters = prepared.parameters
            phase_started = time.perf_counter()
            content_signatures = {
                role: parameter_content_signature(prepared_parameters.roles[role])
                for role in parameter_roles
            }
            components["content_signatures"] = time.perf_counter() - phase_started
            resource = resources.resource(grade, prepared.space)
            candidate_bank = resource.candidate_bank
            if (candidate_bank not in (0, 1) or resource.banks is None
                    or candidate_bank == resource.active_bank):
                raise RuntimeError("Grade resource has no inactive fixed candidate bank")
            primary = resource.banks[candidate_bank]
            role_images = parameter_module.parameter_bank_images(primary)
            for role in parameter_roles:
                image = role_images[role]
                height, width, _channels = parameter_role_shapes[role]
                if tuple(image.size) != (width, height):
                    raise RuntimeError(f"Inactive bank has an invalid {role} image shape")
                image[parameter_module.PARAMETER_IMAGE] = parameter_module.PARAMETER_SCHEMA
                image[parameter_module.PARAMETER_ROLE] = role
                image["_perceptual_grade_image"] = True
                pixels = prepared_parameters.roles[role]
                phase_started = time.perf_counter()
                image.pixels.foreach_set(pixels.ravel())
                image.update()
                components["image_writes"] = components.get("image_writes", 0.) + (
                    time.perf_counter() - phase_started)
                phase_started = time.perf_counter()
                image.pack()
                if image.packed_file is None or image.is_dirty:
                    raise RuntimeError(f"Inactive bank {role} image did not pack cleanly")
                components["image_packing"] = components.get("image_packing", 0.) + (
                    time.perf_counter() - phase_started)
                image[parameter_module.PARAMETER_CONTENT_SIGNATURE] = content_signatures[role]
            phase_started = time.perf_counter()
            parameter_module.set_parameter_bundle_signature(primary, content_signatures)
            primary[resources_module.SIGNATURE] = signature
            components["bundle_receipts"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            valid = (
                parameter_module.parameter_bundle_receipt_matches(primary)
                and all(parameter_module.parameter_image_matches(
                    role_images[role], content_signatures[role], bundle=False)
                        for role in parameter_roles)
                and all(nodes._parameter_role_receipt_matches(
                    role_images[role], role, content_signatures[role]) for role in parameter_roles)
                and bool(resource.trees)
                and resource.active_bank != candidate_bank
                and all(kernel.get(bindings.PARAMETER_BANK_BINDINGS[candidate_bank]) == primary
                        and kernel.get(bindings.PARAMETER_ACTIVE_BANK) == resource.active_bank
                        and nodes._read_parameter_selector(kernel) == resource.active_bank
                        and nodes._parameter_kernel_structure_valid(kernel)
                        for kernel in resource.trees.values())
                and primary.get(resources_module.SIGNATURE) == signature
            )
            components["verification"] = time.perf_counter() - phase_started
            if not valid:
                raise RuntimeError("Inactive candidate bank verification failed")
            report["samples_seconds"].append(time.perf_counter() - started)
            report["sample_components_seconds"].append(components)
        finally:
            preparer.on_timing = previous_timing
            preparation.prepare_tone = previous_prepare_tone
            preparation.prepare_color = previous_prepare_color
            preparation.prepare_parameters = previous_prepare_parameters
            color_preparation._prepare_color_parameters = previous_color_parameters
            color_preparation._prepare_tables = previous_color_tables
            color_preparation._web_chart_lookup = previous_web_chart_lookup
            color_preparation._generate_field = previous_generate_field
            _restore_candidate_bank(
                parameter_module, resources_module, resource, active_bank, candidate_bank,
            )
    report["candidate_bank"] = candidate_bank
    report["active_bank"] = active_bank
    return report


def _install(repository):
    bpy.context.preferences.extensions.repos.new(
        name="Preview FPS timing", module="pg_preview_fps", custom_directory=repository,
    )
    extension = importlib.import_module("bl_ext.pg_preview_fps.perceptual_grade")
    errors = []
    if addon_utils.enable(extension.__name__, default_set=False,
                          handle_error=errors.append) is not extension or errors:
        raise RuntimeError(f"Could not enable the installed extension: {errors}")
    nodes = importlib.import_module(extension.__name__ + ".features.grade.host")
    runtime = importlib.import_module(extension.__name__ + ".application")._runtime
    return nodes, runtime


def _shader(scene, area, mode, nodes, workload):
    for obj in tuple(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.use_compositing = False
    height = 4. * 9 / 16
    mesh = bpy.data.meshes.new("Preview source plane")
    mesh.from_pydata([(-2., -height / 2, 0.), (2., -height / 2, 0.),
                      (2., height / 2, 0.), (-2., height / 2, 0.)], [], [(0, 1, 2, 3)])
    mesh.update()
    uv = mesh.uv_layers.new()
    for loop, value in zip(uv.data, ((0., 0.), (1., 0.), (1., 1.), (0., 1.))):
        loop.uv = value
    obj = bpy.data.objects.new("Preview source plane", mesh)
    scene.collection.objects.link(obj)

    material = bpy.data.materials.new("Preview FPS material")
    material.use_nodes = True
    mesh.materials.append(material)
    tree = material.node_tree
    tree.nodes.clear()
    source = tree.nodes.new("ShaderNodeTexImage")
    source.interpolation = "Closest"
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(coordinates.outputs["UV"], source.inputs["Vector"])
    color, grade, settings = _grade_path(nodes, tree, source.outputs["Color"], workload)
    tree.links.new(color, emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    space = area.spaces.active
    space.overlay.show_overlays = False
    space.show_gizmo = False
    space.region_3d.view_perspective = "ORTHO"
    space.region_3d.view_rotation = Quaternion((1., 0., 0., 0.))
    space.region_3d.view_location = (0., 0., 0.)
    space.region_3d.view_distance = 6.
    space.show_region_ui = False
    space.show_region_toolbar = False
    space.shading.type = "MATERIAL" if mode == "material" else "RENDERED"
    return source, grade, settings, height


def _grade_path(nodes, tree, incoming, workload):
    from tools.perceptual_grade.reports.grade_tree_benchmark_runner import _reference_values

    authored = _reference_values()
    node = tree.nodes.new(nodes.PER_NODE_NODE_TYPES[tree.bl_idname])
    observed = {}
    for group, fields, controls in (
        ("linear", nodes._LINEAR_FIELDS, nodes._linear_controls(node)),
        ("tone", nodes._TONE_FIELDS, nodes._tone_controls(node)),
        ("color", nodes._COLOR_FIELDS, nodes._color_controls(node)),
    ):
        with nodes._suspend(controls):
            for field in fields:
                setattr(controls, field, authored[field][0])
        for field in fields:
            observed[f"{group}.{field}"] = getattr(controls, field)
    failures = nodes._refresh_nodes((node,))
    if failures:
        raise failures[-1][1]
    if workload == "bypass":
        node.mute = True
    tree.links.new(incoming, node.inputs["Color"])
    return node.outputs["Color"], node, observed


def _compositor_graph(nodes, workload=None):
    tree = bpy.data.node_groups.new("Preview FPS Compositor", nodes.COMPOSITOR_TREE)
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    source = tree.nodes.new("CompositorNodeImage")
    color = source.outputs["Image"]
    if workload is None:
        # Force an intermediate allocation to distinguish live AUTO from FULL.
        blur = tree.nodes.new("CompositorNodeBlur")
        blur.inputs["Size"].default_value = (3., 3.)
        tree.links.new(color, blur.inputs["Image"])
        color = blur.outputs["Image"]
        grade = settings = None
    else:
        color, grade, settings = _grade_path(nodes, tree, color, workload)
    viewer = tree.nodes.new("CompositorNodeViewer")
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(color, viewer.inputs["Image"])
    tree.links.new(color, output.inputs["Image"])
    tree.nodes.active = viewer
    return tree, source, grade, settings


def _compositor_areas(window, area, nodes):
    other_areas = {candidate.as_pointer() for candidate in window.screen.areas}
    with bpy.context.temp_override(window=window, area=area):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=.80)
    editor = next(candidate for candidate in window.screen.areas
                  if candidate.as_pointer() not in other_areas)
    # Assign the wider side to the Image Editor regardless of Blender's split origin.
    area, editor = sorted((area, editor), key=lambda candidate: candidate.width, reverse=True)
    area.type = "IMAGE_EDITOR"
    area.spaces.active.show_region_ui = False
    area.spaces.active.show_region_toolbar = False
    editor.type = "NODE_EDITOR"
    editor.ui_type = nodes.COMPOSITOR_TREE
    editor.spaces.active.show_backdrop = True
    return area, editor


def _viewer_image(size):
    image = bpy.data.images.get("Viewer Node")
    if image is not None and image.type == "COMPOSITING" and tuple(image.size) == size:
        return image
    return None


def _set_compositor(scene, editor, tree, size):
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.compositing_node_group = tree
    editor.spaces.active.node_tree = tree
    editor.tag_redraw()


def _precision(scene, editor, nodes):
    from tools.perceptual_grade.reports.full_image_compositor import _precision_probe

    image, value = _precision_probe(bpy)
    tree, source, _, _ = _compositor_graph(nodes)
    source.image = image
    finished = []

    def on_post(*_args):
        finished.append(time.perf_counter_ns())

    bpy.app.handlers.composite_post.append(on_post)
    _set_compositor(scene, editor, tree, tuple(image.size))
    try:
        yield from _wait(lambda: finished, "live Compositor precision probe")
    finally:
        bpy.app.handlers.composite_post.remove(on_post)
    viewer = _viewer_image(tuple(image.size))
    if viewer is None:
        raise RuntimeError("Compositor precision probe did not publish a Viewer image")
    width, height = image.size
    observed = viewer.pixels[4 * ((height // 2) * width + width // 2)]
    return {"device": scene.render.compositor_device, "precision": scene.render.compositor_precision,
            "input": value, "observed": observed}


def _screen_points(window, area, centers, size, plane_height):
    region = _region(area)
    width, height = size
    uv = [(x / width, y / height) for x, y in centers]
    if plane_height is None:
        projected = [region.view2d.view_to_region(u, v, clip=False) for u, v in uv]
    else:
        projected = [location_3d_to_region_2d(
            region, area.spaces.active.region_3d,
            Vector((4. * (u - .5), plane_height * (v - .5), 0.)),
        ) for u, v in uv]
    if any(point is None or not (5 < point[0] < region.width - 5
                                 and 5 < point[1] < region.height - 5) for point in projected):
        raise RuntimeError(f"Source markers are outside the preview region: {projected}")
    return [[round(region.x + x), window.height - 1 - round(region.y + y)] for x, y in projected]


def _request_capture(path, request_id, points):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"enabled": True, "request_id": request_id, "points": points}),
                         encoding="utf-8")
    temporary.replace(path)


def _capture_reader(path):
    with path.open(encoding="utf-8") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if line.endswith("\n"):
                yield json.loads(line)
            else:
                stream.seek(position)
                yield None


def _matching_capture(reader, request_id, condition, report):
    while (capture := next(reader)) is not None:
        if capture["request_id"] == request_id:
            report["last_setup_capture"] = capture
            if condition(capture["observed"]):
                return capture
    return None


def _palette(capture, reports):
    colors = capture["observed"]
    palette = [colors[:8]] * 4 + [[colors[8]]]
    # Require a rising grayscale ramp. This also rejects uncalibrated UI pixels.
    if any(sum(right) <= sum(left) for left, right in zip(colors[:7], colors[1:8])):
        return None
    try:
        reports._validate_palette(palette)
    except ValueError:
        return None
    return palette


def _playback(scene, window, fps, duration, warmup, frame_count, report):
    timeline = next(area for area in window.screen.areas if area.type == "DOPESHEET_EDITOR")
    scene.render.fps = fps
    scene.render.fps_base = 1.
    scene.sync_mode = "FRAME_DROP"
    scene.frame_start, scene.frame_end = 1, frame_count
    window.screen.use_play_3d_editors = True
    window.screen.use_play_image_editors = True
    window.screen.use_play_node_editors = True
    report["timeline"] = []

    def observe(changed_scene, *_args):
        if changed_scene == scene:
            report["timeline"].append({"frame": scene.frame_current, "time_ns": time.perf_counter_ns()})

    bpy.app.handlers.frame_change_post.append(observe)
    try:
        with bpy.context.temp_override(window=window, area=timeline, region=_region(timeline)):
            started = time.perf_counter_ns()
            if bpy.ops.screen.animation_play() != {"FINISHED"}:
                raise RuntimeError("Could not start native Timeline playback")
        begin = started + warmup * 1_000_000_000
        end = begin + duration * 1_000_000_000
        report.update(playback_started_ns=started, started_ns=begin, ended_ns=end)
        while time.perf_counter_ns() < end:
            if not window.screen.is_animation_playing:
                raise RuntimeError("Native playback stopped during the measurement")
            yield .02
        if scene.frame_current < 2 or scene.frame_current >= frame_count:
            raise RuntimeError(f"Native playback reached frame {scene.frame_current} of {frame_count}")
    finally:
        if window.screen.is_animation_playing:
            with bpy.context.temp_override(window=window, area=timeline, region=_region(timeline)):
                bpy.ops.screen.animation_cancel(restore_frame=False)
        bpy.app.handlers.frame_change_post.remove(observe)


def run(config, report):
    from tools.perceptual_grade.reports import preview_fps_source as source_fixture
    from tools.perceptual_grade.reports import preview_fps_timing_report as reports
    from tools.perceptual_grade.reports.full_image_compositor import MODES as devices

    bpy.context.preferences.view.show_splash = False
    if bpy.ops.wm.set_working_color_space(working_space=reports.SPACE) != {"FINISHED"}:
        raise RuntimeError("Could not set the Rec.2020 working space")
    nodes, runtime = _install(config["repository"])
    yield from _wait(lambda: runtime.scheduler.phase == "ready" and not nodes._lifecycle.reset_pending,
                     "installed Grade startup", runtime=runtime)
    if nodes._working_space() != reports.SPACE:
        raise RuntimeError(f"Unexpected working space {nodes._working_space()}")
    window = bpy.context.window_manager.windows[0]
    window.event_simulate(type="ESC", value="PRESS", x=20, y=20)
    window.event_simulate(type="ESC", value="RELEASE", x=20, y=20)
    area = max((area for area in window.screen.areas if area.type == "VIEW_3D"),
               key=lambda area: area.width * area.height)
    scene = window.scene
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.
    scene.view_settings.gamma = 1.
    if hasattr(scene.view_settings, "use_white_balance"):
        scene.view_settings.use_white_balance = False
    scene.display_settings.display_device = "sRGB"
    scene.render.dither_intensity = 0.
    scene.render.resolution_percentage = 100
    gpu.init()
    report["environment"] = {
        "renderer": gpu.platform.renderer_get(), "gpu_backend": gpu.platform.backend_type_get(),
        "gpu_version": gpu.platform.version_get(), "blender": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode(), "cpu": config["cpu"],
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }
    if "llvmpipe" not in report["environment"]["renderer"].lower():
        raise RuntimeError("Expected Mesa llvmpipe")
    width, height = size = config["width"], config["height"]
    mode, workload = config["mode"], config["workload"]
    scene.render.resolution_x, scene.render.resolution_y = size
    calibration = _load_image(config["calibration"], reports.SPACE)
    if tuple(calibration.size) != size or not calibration.is_float:
        raise RuntimeError("Invalid float32 calibration image")

    plane_height = None
    composite_finished = None
    composite_callback = None
    if mode in devices:
        area, editor = _compositor_areas(window, area, nodes)
        scene.render.compositor_device, scene.render.compositor_precision = devices[mode]
        report["precision_evidence"] = yield from _precision(scene, editor, nodes)
        composite_finished = []

        def on_post(*_args):
            composite_finished.append(time.perf_counter_ns())

        composite_callback = on_post
        bpy.app.handlers.composite_post.append(composite_callback)
        tree, source, grade, settings = _compositor_graph(nodes, workload)
    else:
        report["precision_evidence"] = None
        source, grade, settings, plane_height = _shader(scene, area, mode, nodes, workload)
    source.image = calibration
    settings_description = asdict(nodes._settings_for_node(grade, nodes._working_space()))
    report["grade_settings"] = settings_description
    report["grade_muted"] = grade.mute
    report["working_space"] = nodes._working_space()
    yield from _wait(lambda: nodes._node_kernel_current(grade), "full Grade publication",
                     runtime=runtime)
    if config.get("measure_bank_preparation"):
        report["bank_preparation"] = _prepare_candidate_bank(
            nodes, grade, settings_description, config["bank_preparation_samples"]
        )
    signature = nodes._settings_signature_for(grade)
    if mode in devices:
        _set_compositor(scene, editor, tree, size)
        yield from _wait(lambda: composite_finished and _viewer_image(size)
                         and not bpy.app.is_job_running("COMPOSITE"),
                         "live Compositor source image")
        area.spaces.active.image = _viewer_image(size)
        if area.spaces.active.image is None:
            raise RuntimeError("Compositor did not publish a Viewer image for the source size")
        with bpy.context.temp_override(window=window, area=area, region=_region(area)):
            bpy.ops.image.view_all(fit_view=True)
        area.tag_redraw()
        yield .05
    else:
        area.tag_redraw()
        yield .25

    request = Path(config["capture_request"])
    trace = Path(config["capture_trace"])
    centers = source_fixture.calibration_centers(*size)
    report["calibration_points"] = _screen_points(window, area, centers, size, plane_height)
    report["calibration_input"] = [
        list(calibration.pixels[4 * (y * width + x):4 * (y * width + x) + 3]) for x, y in centers
    ]
    _request_capture(request, "palette", report["calibration_points"])
    yield from _wait(trace.exists, "X11 capture trace")
    # The sampler creates the trace before observing the first enabled request.
    reader = _capture_reader(trace)
    try:
        palette_capture = yield from _wait(
            lambda: _matching_capture(reader, "palette", lambda colors: _palette(
                {"observed": colors}, reports) is not None, report), "displayed calibration palette",
            timeout=35.,
        )
        report["palette"] = palette = _palette(palette_capture, reports)
        report["palette_capture"] = palette_capture
        sequence = _load_image(config["sequence"], reports.SPACE)
        if tuple(sequence.size) != size or not sequence.is_float:
            raise RuntimeError("Invalid float32 source sequence")
        sequence.source = "SEQUENCE"
        source.image = sequence
        image_user = getattr(source, "image_user", source)
        image_user.frame_start = 1
        image_user.frame_duration = config["frame_count"]
        image_user.frame_offset = 0
        image_user.use_cyclic = False
        image_user.use_auto_refresh = True
        scene.frame_set(2)
        if composite_finished is not None:
            completed = len(composite_finished)
            yield from _wait(lambda: len(composite_finished) > completed
                             and not bpy.app.is_job_running("COMPOSITE"),
                             "Compositor sequence frame 2")
        scene.frame_set(1)
        if composite_finished is not None:
            completed = len(composite_finished)
            yield from _wait(lambda: len(composite_finished) > completed
                             and not bpy.app.is_job_running("COMPOSITE"),
                             "Compositor sequence frame 1")
        area.tag_redraw()
        points = _screen_points(window, area, source_fixture.marker_centers(*size), size, plane_height)
        _request_capture(request, "sequence", points)
        report["calibration_capture"] = yield from _wait(
            lambda: _matching_capture(reader, "sequence",
                                      lambda colors: reports.decode_frame(colors, palette) == 1, report),
            "displayed source frame 1", timeout=35.,
        )
    finally:
        reader.close()
        if composite_callback is not None and composite_callback in bpy.app.handlers.composite_post:
            bpy.app.handlers.composite_post.remove(composite_callback)

    region = _region(area)
    report.update(preview_region=[region.x, region.y, region.width, region.height],
                  window_size=[window.width, window.height], capture_points=points,
                  working_space=reports.SPACE,
                  view_distance=(area.spaces.active.region_3d.view_distance
                                 if mode not in devices else None),
                  taa_samples=getattr(scene.eevee, "taa_samples", None),
                  compositor_device=scene.render.compositor_device if mode in devices else None,
                  compositor_precision=scene.render.compositor_precision if mode in devices else None)
    yield from _playback(scene, window, config["fps"], config["duration"],
                         reports.WARMUP_SECONDS, config["frame_count"], report)
    if (not nodes._node_kernel_current(grade) or nodes._settings_signature_for(grade) != signature
            or grade.mute != report["grade_muted"]):
        raise RuntimeError("Grade ceased to be current during the preview measurement")


def main(config):
    # Keep Blender's bundled NumPy first, then load Buck's report helpers.
    sys.path.extend(config["import_paths"])
    report = {field: config[field] for field in
              ("width", "height", "mode", "workload", "fps", "source_identity")}
    report["completed"] = False
    path = Path(config["report"])
    iterator = run(config, report)

    def advance():
        try:
            return next(iterator)
        except StopIteration:
            report["error"] = None
            report["completed"] = True
        except Exception:
            report["error"] = traceback.format_exc()
            print(report["error"], flush=True)
            print({key: report.get(key) for key in
                   ("calibration_points", "calibration_input", "last_setup_capture", "palette")}, flush=True)
            report["completed"] = False
        path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        bpy.ops.wm.quit_blender()
        return None

    bpy.app.timers.register(advance, first_interval=.1)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8")))
