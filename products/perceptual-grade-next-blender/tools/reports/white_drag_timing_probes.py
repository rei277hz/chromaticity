"""Observe the installed Grade during a benchmark session."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
import math
from threading import local
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def collect_probes(nodes, node, *, detailed):
    publications, spans = [], []
    pointer = node.as_pointer()
    context = local()
    original_publish = nodes._publish_grade_parameters
    package = nodes.__package__.rsplit(".features.grade", 1)[0]
    preparation = import_module(f"{package}.features.grade.preparation") if detailed else None

    def record(stage, start, end, **metadata):
        spans.append({"stage": stage, "start_ns": start, "end_ns": end,
                      "signature": getattr(context, "signature", None), **metadata})

    def applied_signature():
        state = nodes._node_stores[pointer]["state"]
        return state.applied_signature if state.error is None else None

    def publish(source, records, prepared, **kwargs):
        before = applied_signature()
        worker_signature = numerical_signature = None
        if detailed:
            settings = nodes.Settings(
                linear=prepared.linear.settings, tone=prepared.tone.settings,
                color=prepared.color.settings, space=prepared.space,
            )
            values = nodes._snapshot_values(settings)
            worker_signature = nodes._preparation_signature(values, prepared.space)
            numerical_signature = preparation.preparation_signature(settings)
            context.signature = nodes._signature(node.id_data.bl_idname, values, prepared.space)
        start = perf_counter_ns()
        try:
            failures = original_publish(source, records, prepared, **kwargs)
            end = perf_counter_ns()
            after = applied_signature()
            if after is not None and after != before and not failures:
                publications.append({"signature": after, "ns": end,
                                     "xy": tuple(prepared.linear.settings.source_xy),
                                     "preparation_signature": worker_signature,
                                     "numerical_signature": numerical_signature})
            return failures
        finally:
            if detailed:
                record("publication", start, perf_counter_ns(),
                       preparation_signature=worker_signature, numerical_signature=numerical_signature)
                context.signature = None

    with ExitStack() as stack:
        stack.enter_context(patch.object(nodes, "_publish_grade_parameters", publish))
        if detailed:
            _install_details(stack, nodes, record, context, package, preparation)
        yield SimpleNamespace(publications=publications, spans=spans)


def _install_details(stack, nodes, record, context, package, preparation):
    publisher = import_module(f"{package}.features.grade.publisher")
    parameters = import_module(f"{package}.kernel.stage2_parameters")
    color = import_module(f"{package}.kernel.color_prepare")
    white = import_module(f"{package}.features.vectorscope.white_drag").WhiteDrag
    scope_module = import_module(f"{package}.features.vectorscope.runtime")
    scope = type(nodes.vectorscope_ui._runtime)

    def install(owner, name, hook):
        stack.enter_context(patch.object(owner, name, hook))

    def timed(original, stage, describe=None):
        def observe(*args, **kwargs):
            metadata = {} if describe is None else describe(*args)
            start = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                record(stage, start, perf_counter_ns(), **metadata)
        return observe

    def image_metadata(image, *_args):
        role = image.get(nodes.PARAMETER_ROLE, "parameter")
        return {"role": role, "bytes": 4 * math.prod(parameters.PARAMETER_ROLE_SHAPES[role])}

    roles_by_shape = {shape: role for role, shape in parameters.PARAMETER_ROLE_SHAPES.items()}

    def payload_metadata(pixels):
        return {"role": roles_by_shape[pixels.shape], "bytes": pixels.nbytes}

    image_matches = parameters.parameter_image_matches

    def verify_image(image, *args, **kwargs):
        metadata = image_metadata(image)
        parent = getattr(context, "verification", None)
        children = []
        context.verification = children
        start = perf_counter_ns()
        try:
            return image_matches(image, *args, **kwargs)
        finally:
            end = perf_counter_ns()
            context.verification = parent
            if parent is not None:
                parent.append((start, end))
            # Bundle validation calls the same verifier for each child image.
            # Preserve the wall interval and report exclusive work per role.
            record("verify_image", start, end, exclusive_ns=end - start - sum(
                finish - begin for begin, finish in children
            ), **metadata)

    run_publication = publisher.run_bank_publication

    def observe_bank(active_bank, operations, **kwargs):
        observed = {action: timed(operation, f"publication_{action}")
                    for action, operation in operations.items()}
        return run_publication(active_bank, observed, **kwargs)

    preparer = nodes._grade_preparer
    previous_timing = preparer.on_timing
    stage_for_component = {"linear": "prepare_linear", "tone": "prepare_tone_color",
                           "boundary": "prepare_boundary", "join": "prepare_total"}

    def timing(signature, component, start, end):
        record(stage_for_component[component], round(start * 1e9), round(end * 1e9),
               numerical_signature=signature)
        if previous_timing is not None:
            previous_timing(signature, component, start, end)

    runtime = nodes._preparation_runtime
    previous_event = runtime.on_event
    starts = {}

    def preparation_event(event, **fields):
        if fields.get("lane") == "grade":
            signature = fields.get("signature")
            if event == "preparation_execute_start":
                starts[signature] = perf_counter_ns()
            elif event == "preparation_execute_finish" and signature in starts:
                record("worker_execute", starts.pop(signature), perf_counter_ns(),
                       preparation_signature=signature, error=fields.get("error"))
        if previous_event is not None:
            previous_event(event, **fields)

    install(preparer, "on_timing", timing)
    install(runtime, "on_event", preparation_event)
    install(publisher, "run_bank_publication", observe_bank)
    install(publisher, "parameter_content_signature", timed(
        publisher.parameter_content_signature, "hash_candidate", payload_metadata))
    install(parameters, "parameter_content_signature", timed(
        parameters.parameter_content_signature, "hash_readback", payload_metadata))
    for owner in (nodes, publisher, parameters):
        install(owner, "parameter_image_matches", verify_image)
    for name, stage in (("_write_grade_parameters", "write_image"),
                        ("_pack_grade_parameters", "pack_image")):
        install(nodes, name, timed(getattr(nodes, name), stage, image_metadata))
    install(preparation, "prepare_parameters", timed(preparation.prepare_parameters, "prepare_atlas"))
    if hasattr(color, "_web_chart_lookup"):
        install(color, "_web_chart_lookup", timed(color._web_chart_lookup, "prepare_web_chart"))
    install(white, "move", timed(white.move, "pointer_solve"))
    if hasattr(scope_module, "_analyze_pixels"):
        install(scope_module, "_analyze_pixels", timed(scope_module._analyze_pixels, "scope_analyze"))
    else:
        install(scope, "_analyze_payload", timed(scope._analyze_payload, "scope_analyze"))
