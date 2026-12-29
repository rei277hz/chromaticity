"""Measure a confirmed shared Grade edit through native kernel publication in Blender."""

import asyncio
from contextlib import ExitStack, contextmanager
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from unittest.mock import patch


NODE_BUCKETS = (
    "linear", "warp", "tone", "black", "toning", "warp_exposure",
    "appearance", "output", "parameter_binding_aux",
    "group_endpoints_aux", "decode_aux", "alpha_restore_aux",
)


def _reference_values():
    return {
        "linear.exposure": (0., .5),
        "tone.input_low_midtones_ev": (0, .5),
        "tone.input_midtones_ev": (0, 1),
        "tone.shadow_contrast": (0., .5),
        "tone.midtone_contrast": (0., -.5),
        "tone.white_contrast": (0., .5),
        "grade.warp_exposure_stops_0": (0., .5),
        "grade.toning_a_0": (0., 5.),
        "grade.saturation_contrast": (1., 1.25),
        "grade.saturation_stops": (0., .5),
        "grade.shadow_saturation": (0., .25),
        "grade.highlight_saturation": (0., -.25),
    }


def _configure_image_grade(nodes, grade):
    # Use a fixed, nonidentity Grade for the connected versus muted image
    # workloads. The tree benchmark starts from reset for each isolated edit.
    return _configure_grade(nodes, grade, {
        "linear.exposure": -.5,
        "tone.input_midtones_ev": .25,
        "tone.white_contrast": .25,
        "grade.warp_exposure_stops_0": .125,
        "grade.toning_a_0": 1.,
        "grade.saturation_contrast": 1.2,
        "grade.saturation_stops": .125,
        "grade.shadow_saturation": .2,
        "grade.highlight_saturation": -.3,
    })


def _configure_grade(nodes, grade, values):
    observed = {}
    controls_by_group = {
        "linear": (nodes._linear_controls(grade), nodes._LINEAR_FIELDS),
        "tone": (nodes._tone_controls(grade), nodes._TONE_FIELDS),
        "grade": (nodes._grade_controls(grade), nodes._GRADE_FIELDS),
    }
    with ExitStack() as stack:
        for controls, _fields in controls_by_group.values():
            stack.enter_context(nodes._suspend(controls))
        for setting, value in values.items():
            group, field = setting.split(".", 1)
            controls, fields = controls_by_group[group]
            if field not in fields:
                raise ValueError(f"Unknown Grade benchmark control {setting}")
            setattr(controls, field, value)
    for setting in values:
        group, field = setting.split(".", 1)
        controls = controls_by_group[group][0]
        observed[setting] = getattr(controls, field)
    return observed


def _node_counts(kernel, attribution):
    if set(attribution) - set(NODE_BUCKETS):
        raise ValueError("Template attribution contains unknown Grade node buckets")
    attribution = {bucket: tuple(attribution.get(bucket, ())) for bucket in NODE_BUCKETS}
    assigned = [name for names in attribution.values() for name in names]
    actual = {node.name for node in kernel.nodes}
    if len(assigned) != len(actual) or set(assigned) != actual:
        raise ValueError(f"{kernel.name}: template attribution differs from installed node names")
    counts = {bucket: len(attribution[bucket]) for bucket in NODE_BUCKETS}
    return counts


def _images(nodes, kernel):
    slots = {}
    def observe(bank, role, image, signature):
        if (image is None or not image.is_float or image.use_half_precision or image.channels != 4
                or not signature):
            raise RuntimeError(f"Missing RGBA32F helper or content receipt for {bank}/{role}")
        width, height = image.size
        slots[bank, role] = {
            "role": role, "bank": bank, "width": width, "height": height,
            "channels": image.channels, "format": "RGBA32F", "bytes": width * height * 16,
            "pointer": image.as_pointer(), "signature": signature,
        }

    for bank, key in enumerate(nodes.PARAMETER_BANK_BINDINGS):
        primary = kernel[key]
        if not nodes.parameter_bundle_receipt_matches(primary):
            raise RuntimeError("Grade bank has invalid content receipts")
        for role, image in nodes.parameter_bank_images(primary).items():
            observe(bank, role, image, image[nodes.PARAMETER_CONTENT_SIGNATURE])
    if set(slots) != {(bank, "parameter") for bank in (0, 1)}:
        raise RuntimeError("Current Grade templates must contain only two parameter-bank images")
    templates = importlib.import_module("...kernel.node_templates", package=nodes.__package__)
    capacity = {node.image for node in kernel.nodes if node.get(templates.TEMPLATE_SLOT) == templates.SLOT_CAPACITY}
    if len(capacity) != 1 or None in capacity:
        raise RuntimeError("Output requires a single capacity image")
    image, = capacity
    observe(None, "capacity", image, templates._image_content_sha256(image))
    if len({item["pointer"] for item in slots.values()}) != len(slots):
        raise RuntimeError("Grade bank roles are unexpectedly aliased")
    return slots


def _environment(bpy, numpy):
    cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    cpu = next(line.partition(":")[2].strip() for line in cpu_info if line.startswith("model name"))
    return {
        "blender": bpy.app.version_string, "blender_build": bpy.app.build_hash.decode("ascii"),
        "numpy": numpy.__version__, "cpu": cpu, "architecture": platform.machine(),
        "cpu_count": os.cpu_count(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }


def _host_graph(bpy, nodes, tree_type):
    if tree_type == nodes.SHADER_TREE:
        material = bpy.data.materials.new("Grade benchmark")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        source = tree.nodes.new("ShaderNodeRGB").outputs["Color"]
        emission = tree.nodes.new("ShaderNodeEmission")
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
        return tree, source, emission.inputs["Color"]
    if tree_type != nodes.COMPOSITOR_TREE:
        raise ValueError(tree_type)
    scene = bpy.context.scene
    tree = bpy.data.node_groups.new("Grade benchmark", tree_type)
    tree.interface.new_socket(name="Image", in_out="INPUT", socket_type="NodeSocketColor")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    source = tree.nodes.new("NodeGroupInput").outputs["Image"]
    sink = tree.nodes.new("NodeGroupOutput").inputs["Image"]
    scene.compositing_node_group = tree
    return tree, source, sink


@contextmanager
def _trace_helpers(nodes, preparation, kernel_prepare):
    """Time the PG 0.1 preparation and its parameter-image publication."""
    roles = {
        role: {"preparation_seconds": 0. if role in nodes.PARAMETER_ROLES else None,
               "writes": 0, "bytes_written": 0, "write_seconds": 0., "pack_seconds": 0.}
        for role in (*nodes.PARAMETER_ROLES, "capacity")
    }
    components = {}

    def time_call(role, key, fn, *args, **kwargs):
        started = time.perf_counter()
        result = fn(*args, **kwargs)
        duration = time.perf_counter() - started
        roles[role][key] = (roles[role][key] or 0.) + duration
        return result

    def timed_role(role, func, component=None):
        def timed(*args, **kwargs):
            started = time.perf_counter()
            result = time_call(role, "preparation_seconds", func, *args, **kwargs)
            if component:
                components[component] = time.perf_counter() - started
            return result
        return timed

    original_write = nodes._write_grade_parameters
    def write(image, pixels):
        role = image[nodes.PARAMETER_ROLE]
        roles[role]["writes"] += 1
        roles[role]["bytes_written"] += pixels.nbytes
        return time_call(role, "write_seconds", original_write, image, pixels)

    original_pack = nodes._pack_grade_parameters
    def pack(image):
        return time_call(image[nodes.PARAMETER_ROLE], "pack_seconds", original_pack, image)

    original_timing = nodes._grade_preparer.on_timing
    def trace(signature, component, started, finished):
        components[component] = finished - started
        if original_timing is not None:
            original_timing(signature, component, started, finished)

    with ExitStack() as stack:
        for owner, name, hook in (
                (kernel_prepare, "prepare_tone",
                 timed_role("parameter", kernel_prepare.prepare_tone, "tone_spline")),
                (preparation, "prepare_parameters",
                 timed_role("parameter", preparation.prepare_parameters, "parameter_assembly")),
                (nodes, "_write_grade_parameters", write), (nodes, "_pack_grade_parameters", pack),
                (nodes._grade_preparer, "on_timing", trace)):
            stack.enter_context(patch.object(owner, name, hook))
        yield components, roles


def _publish(nodes, publication_type, source, request, prepared):
    signature, _settings, lane, progressive, session = request
    if lane != "grade" or progressive or session is not None:
        raise ValueError("Expected a complete shared Grade request")
    receipt = publication_type(source, signature, prepared, None, "full", lane, progressive, session)
    failures = nodes._handle_preparation_completions((receipt,), (source,))
    if failures:
        raise failures[-1][1]
    if (source, lane) in nodes._grade_resources.pending:
        raise RuntimeError("Grade benchmark publication was deferred")


@contextmanager
def _capture_requests(nodes):
    requests = []

    def capture(source, request):
        requests.append((source, request))

    with patch.object(nodes, "_schedule_preparation", capture):
        yield requests


def _measure_edit(nodes, modules, runner, node, source, setting, target, reference_snapshot, baseline):
    preparation, kernel_prepare, publication_type = modules
    group, field = setting.split(".")
    controls = {
        "linear": nodes._linear_controls(node.pg_grade),
        "tone": nodes._tone_controls(node.pg_grade),
        "grade": nodes._grade_controls(node.pg_grade),
    }[group]
    old_bank, generation, before = baseline
    with (_trace_helpers(nodes, preparation, kernel_prepare)
          as (components, roles),
          _capture_requests(nodes) as requests):
        started = time.perf_counter()
        setattr(controls, field, target)
        edit_finished = time.perf_counter()
        if len(requests) != 1 or requests[0][0] is not source:
            raise RuntimeError(f"{setting}: expected one preparation request for this Grade")
        request = requests[0][1]
        prepared = runner.run(nodes._grade_preparer.prepare(request[1]))
        preparation_finished = time.perf_counter()
        _publish(nodes, publication_type, source, request, prepared)
        finished = time.perf_counter()
    kernel = nodes._kernel_for_node(node)
    bank = kernel[nodes.PARAMETER_ACTIVE_BANK]
    if (request[1] == reference_snapshot or not nodes._node_kernel_current(node) or bank != 1 - old_bank
            or nodes._read_parameter_selector(kernel) != bank
            or kernel[nodes.PARAMETER_GENERATION] <= generation
            or kernel[nodes.PARAMETER_BANK_BINDINGS[bank]][nodes.PARAMETER_SIGNATURE]
            != request[0]):
        raise RuntimeError(f"{setting}: intended edit did not become the current kernel")
    after = _images(nodes, kernel)
    for role, measurements in roles.items():
        old = before[old_bank if role in nodes.PARAMETER_ROLES else None, role]
        new = after[bank if role in nodes.PARAMETER_ROLES else None, role]
        measurements["changed"] = old["signature"] != new["signature"]
        measurements["replaced"] = any(before[key]["pointer"] != after[key]["pointer"]
                                       for key in before if key[1] == role)
    return getattr(controls, field), {
        "total_seconds": finished - started,
        "edit_seconds": edit_finished - started,
        "preparation_seconds": preparation_finished - edit_finished,
        "publication_seconds": finished - preparation_finished,
        "components": components, "roles": roles,
    }


def _run_cases(config, report, bpy, nodes, modules, attribution):
    tree_type = config["tree_type"]
    _preparation, _kernel_prepare, publication_type = modules
    tree, incoming, outgoing = _host_graph(bpy, nodes, tree_type)
    values = _reference_values()
    fields = [f"{group}.{field}"
              for group, names in (("linear", nodes._LINEAR_FIELDS), ("tone", nodes._TONE_FIELDS),
                                   ("grade", nodes._GRADE_FIELDS))
              for field in names]
    selected = config.get("fields", tuple(values))
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(fields):
        raise ValueError(f"Unknown, empty, or duplicate Grade settings: {selected}")
    reference_snapshot = reference_prepared = None
    with asyncio.Runner() as runner:
        for setting in selected:
            target = values[setting][1]
            case = {"setting": setting, "samples": []}
            report["cases"].append(case)
            for _ in range(config.get("samples", 5)):
                # The candidate bank must also contain the reference. Reusing the
                # previous edit's inactive bank would charge unrelated upload work.
                grade = nodes._make_grade()
                reference = _configure_grade(nodes, grade, {key: pair[0] for key, pair in values.items()})
                node = tree.nodes.new(nodes.NODE_TYPES[tree_type])
                with _capture_requests(nodes) as requests:
                    node.pg_grade = grade
                if len(requests) != 1:
                    raise RuntimeError(f"{setting}: expected one preparation request for new Grade")
                source, request = requests[0]
                if reference_snapshot is None:
                    reference_snapshot = request[1]
                    reference_prepared = runner.run(nodes._grade_preparer.prepare(reference_snapshot))
                    report["reference"] = reference
                if request[1] != reference_snapshot or reference != report["reference"]:
                    raise RuntimeError("The reference Grade changed between benchmark samples")
                _publish(nodes, publication_type, source, request, reference_prepared)
                tree.links.new(incoming, node.inputs["Color"])
                tree.links.new(node.outputs["Color"], outgoing)
                if not nodes._node_kernel_current(node):
                    raise RuntimeError(f"{setting}: reference kernel was not installed")
                kernel = nodes._kernel_for_node(node)
                counts = _node_counts(kernel, attribution)
                slots = _images(nodes, kernel)
                inventory = [{key: value for key, value in item.items()
                              if key not in {"pointer", "signature"}} for item in slots.values()]
                if "images" not in report:
                    report.update(images=inventory, node_counts=counts, node_total=len(kernel.nodes))
                if (counts != report["node_counts"]
                        or inventory != report["images"]
                        or any(slots[0, role]["signature"] != slots[1, role]["signature"]
                               for role in nodes.PARAMETER_ROLES)):
                    raise RuntimeError(f"{setting}: inconsistent reference node or helper inventory")
                baseline = (kernel[nodes.PARAMETER_ACTIVE_BANK], kernel[nodes.PARAMETER_GENERATION], slots)
                value, sample = _measure_edit(
                    nodes, modules, runner, node, source, setting, target, reference_snapshot, baseline,
                )
                if value == reference[setting] or case.setdefault("value", value) != value:
                    raise RuntimeError(f"{setting}: expected a reproducible, effective edit")
                case["samples"].append(sample)
                pointer = node.as_pointer()
                kernel_pointer = kernel.as_pointer()
                image_pointers = {item["pointer"] for item in slots.values()}
                tree.nodes.remove(node)
                if pointer in nodes._node_stores or grade.users:
                    raise RuntimeError(f"{setting}: Grade owner survived fixture disposal")
                if (kernel_pointer in {item.as_pointer() for item in bpy.data.node_groups}
                        or image_pointers & {item.as_pointer() for item in bpy.data.images}):
                    raise RuntimeError(f"{setting}: Grade kernel resources survived fixture disposal")
                bpy.data.node_groups.remove(grade)


def run(config):
    import addon_utils
    import bpy
    import numpy

    tree_type = config["tree_type"]
    report = {
        "schema": 2, "completed": False, "tree_type": tree_type, "cases": [],
        "space": "Linear Rec.709", "environment": _environment(bpy, numpy),
    }
    try:
        bpy.context.preferences.extensions.repos.new(
            name="Grade benchmark", module="pg_tree_benchmark", custom_directory=config["repository"],
        )
        extension = importlib.import_module("bl_ext.pg_tree_benchmark.perceptual_grade")
        errors = []
        enabled = addon_utils.enable(extension.__name__, default_set=False, handle_error=errors.append)
        if enabled is not extension or errors:
            raise RuntimeError(f"Could not enable installed extension: {errors}")
        def module(name):
            return importlib.import_module("." + name, package=extension.__name__)

        nodes = module("features.grade.host")
        runtime = module("application")._runtime
        deadline = time.monotonic() + 120.
        while runtime.scheduler.phase != "ready" or nodes._lifecycle.reset_pending:
            runtime._scheduler_tick()
            if time.monotonic() >= deadline:
                raise TimeoutError("Grade startup reconciliation timed out")
            time.sleep(.005)
        if nodes._working_space() != report["space"]:
            raise RuntimeError(f"Unexpected Blender working space {nodes._working_space()}")
        modules = (module("features.grade.preparation"), module("kernel.prepare"),
                   module("runtime.preparation").Publication)
        manifest = json.loads(Path(config["attribution"]).read_text(encoding="utf-8"))
        _run_cases(config, report, bpy, nodes, modules,
                   manifest["grade_node_attribution"][tree_type])
        report["completed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        Path(config["report"]).write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    config_path = Path(sys.argv[sys.argv.index("--") + 1])
    run(json.loads(config_path.read_text(encoding="utf-8")))
