"""Temporary, passive observers for a single installed Gizmo gesture."""

from contextlib import ExitStack, contextmanager
import hashlib
from importlib import import_module
from threading import local
from time import perf_counter_ns as now
from unittest.mock import patch


def digest(array):
    return hashlib.blake2s(memoryview(array).cast("B"), digest_size=12).hexdigest()


def ticket_fields(ticket):
    return dict(generation=ticket.generation, revision=ticket.revision,
                source=ticket.source_generation, capture=ticket.capture_signature,
                analysis=ticket.analysis_signature)


def _task_name(task):
    if task.image_preview:
        return "preview"
    return task.kind


def _host(stack, nodes, key, trace):
    """Bound the work around advance and locate editor redraws in its gaps."""
    import bpy

    trace.update(host=[], regions=[], compilation=[], gate_blocks=[], invalidations=[], bake_modes=[])

    runtime = nodes.vectorscope_ui._runtime
    invalidate = runtime.invalidate
    set_mode = nodes._bake.set_mode

    def observed_invalidate(scene=None, changed_ids=(), **kwargs):
        before = runtime._revision(key)
        affected = invalidate(scene, changed_ids, **kwargs)
        if key in affected:
            watched = runtime.dependencies.get(key, ())
            matches = []
            for item in changed_ids:
                try:
                    if item.as_pointer() in watched:
                        matches.append([item.bl_rna.identifier, item.name])
                except ReferenceError:
                    continue
            trace["invalidations"].append([now(), before, runtime._revision(key), matches])
        return affected

    def observed_mode(node, enabled, **kwargs):
        before = bool(node.pg_use_bake)
        result = set_mode(node, enabled, **kwargs)
        trace["bake_modes"].append([now(), node.bl_idname, before, enabled, bool(node.pg_use_bake)])
        return result

    stack.enter_context(patch.object(runtime, "invalidate", observed_invalidate))
    stack.enter_context(patch.object(nodes._bake, "set_mode", observed_mode))

    def timed(name):
        method = getattr(nodes, name)

        def observed(*args, **kwargs):
            start = now()
            try:
                return method(*args, **kwargs)
            finally:
                label = name
                if name == "_redraw_node_editors":
                    header = args[0] if args else kwargs.get("header_tree")
                    label = "redraw_all" if header is None else "redraw_headers"
                trace["host"].append([label, start, now()])

        return observed

    for name in ("observe_scheduled_work", "collect_viewer_receipts", "_publish_grade_parameters",
                 "_redraw_node_editors", "_write_output_sockets", "_schedule_preparation"):
        stack.enter_context(patch.object(nodes, name, timed(name)))

    gate = nodes._grade_resources.gate
    activity = gate._activity_reason

    def observed_activity(**kwargs):
        reason = activity(**kwargs)
        if reason is not None:
            trace["gate_blocks"].append([now(), reason])
        return reason

    stack.enter_context(patch.object(gate, "_activity_reason", observed_activity))

    def mark(area, stage):
        if area == "editor" and nodes.vectorscope_ui.editor.key(
                bpy.context.window, bpy.context.area) != key:
            area = "other_editor"
        stamp = now()
        trace["regions"].append([area, stage, stamp])
        if area == "viewport":
            trace["compilation"].append([stamp, bpy.app.is_job_running("SHADER_COMPILATION")])

    for area, owner in (("viewport", bpy.types.SpaceView3D), ("editor", bpy.types.SpaceNodeEditor)):
        stages = ("PRE_VIEW", "POST_VIEW", "POST_PIXEL") if area == "viewport" else ("PRE_VIEW", "POST_PIXEL")
        for stage in stages:
            handle = owner.draw_handler_add(mark, (area, stage), "WINDOW", stage)
            stack.callback(owner.draw_handler_remove, handle, "WINDOW")

    def before_update(_scene, _graph):
        trace["regions"].append(["depsgraph", "pre", now()])

    def after_update(_scene, _graph):
        trace["regions"].append(["depsgraph", "post", now()])

    handlers = bpy.app.handlers
    for group, callback in ((handlers.depsgraph_update_pre, before_update),
                            (handlers.depsgraph_update_post, after_update)):
        group.append(callback)
        stack.callback(group.remove, callback)


def _scheduler(stack, nodes, trace):
    ui = nodes.vectorscope_ui
    scheduler = ui._runtime.coordinator
    trace["offers"] = []
    dispatch = scheduler.dispatch_cached_plot

    def task_label(task):
        parts = task.key if isinstance(task.key, tuple) else (task.key,)
        return "/".join(part for part in parts if isinstance(part, str)) or task.kind

    choice = scheduler._choice
    offer = None

    def observed_choice(*args, **kwargs):
        result = choice(*args, **kwargs)
        if offer is not None:
            offer["selected"] = None if result[0] is None else task_label(result[0])
        return result

    def observed_dispatch(offers, observe_work, start):
        nonlocal offer
        if not offers:
            return dispatch(offers, observe_work, start)
        offer = dict(ns=now(), phase=scheduler.phase, owed=scheduler._state.owed)

        def attempt(ticket):
            offer["attempt"] = ticket.generation
            return start(ticket)

        try:
            offer["accepted"] = dispatch(offers, observe_work, attempt)
            offer["pending"] = [task_label(t) for t in scheduler._tasks.values()
                                if t.kind in ("render", "lifecycle", "output_retry", "frame", "retirement")]
            trace["offers"].append(offer)
            return offer["accepted"]
        finally:
            offer = None

    advance = scheduler.advance
    runnable = scheduler._runnable
    run = scheduler._run_task
    collect = scheduler._collect_plot
    refresh = ui._refresh_editors
    turn = None

    def observed_refresh():
        start = now()
        delay = refresh()
        trace["refresh"].append(dict(start=start, end=now(), delay=delay))
        return delay

    def observed_advance(**kwargs):
        nonlocal turn
        turn = dict(start=now(), selected=None, plot="absent", owed=scheduler._state.owed)
        try:
            delay = advance(**kwargs)
            # The application timer clamps the shared scheduler's recommendation.
            turn.update(end=now(), delay=.02 if delay is None else max(.005, min(.02, delay)))
            trace["turns"].append(turn)
            return delay
        finally:
            turn = None

    def observed_runnable(task, when, **kwargs):
        result = runnable(task, when, **kwargs)
        if task.kind == "plot" and turn is not None and turn["selected"] is None:
            if result:
                reason = "eligible"
            elif task.due > when:
                reason = "backoff" if task.in_backoff else "not_due"
            elif any(scheduler.has(k) for k in task.prerequisites):
                reason = "prerequisite"
            else:
                reason = "not_ready"
            turn.update(plot=reason, interactive=task.interactive_plot, due_delta_ms=(task.due-when)*1000)
        return result

    def observed_run(task, offered=None):
        entry = turn
        if entry is not None:
            if entry["selected"] is not None:
                # A retirement poll can precede the ordinary task in the same turn.
                entry["retirement"] = {k: entry.pop(k) for k in tuple(entry)
                                       if k.startswith("task_") or k == "selected"}
            entry.update(selected=_task_name(task), task_id=task.serial, task_key=task_label(task),
                         task_resources=task.resources, task_due=task.due)
            if task.key == ("grade", "preparation-retirement"):
                work = nodes._preparation_runtime._host_active
                entry["task_phase"] = None if work is None else work.state.phase
            entry["task_start"] = now()
        try:
            return run(task, offered)
        finally:
            if entry is not None:
                entry["task_end"] = now()

    def observed_collect(task):
        start = now()
        try:
            return collect(task)
        finally:
            if turn is not None:
                turn["plot_check"] = dict(task_id=task.serial, start=start, end=now())

    for owner, field, observer in (
        (scheduler, "dispatch_cached_plot", observed_dispatch), (scheduler, "_choice", observed_choice),
        (scheduler, "advance", observed_advance), (scheduler, "_runnable", observed_runnable),
        (scheduler, "_collect_plot", observed_collect),
        (scheduler, "_run_task", observed_run), (ui, "_refresh_editors", observed_refresh),
    ):
        stack.enter_context(patch.object(owner, field, observer))


def _analysis(stack, ui, trace):
    runtime = ui._runtime
    module = import_module(runtime.__class__.__module__)
    kernel = import_module(module.__package__.rsplit(".features.", 1)[0] + ".kernel.prepare")
    context = local()
    start = runtime._start
    submit = runtime.analysis_executor.submit
    poll = runtime._poll_analysis_once
    display = runtime.on_display
    issued = None

    def observed_start(ticket, **kwargs):
        nonlocal issued
        issued = ticket.generation
        trace["tasks"].append(dict(start=now(), immediate="cached" in kwargs, **ticket_fields(ticket)))
        try:
            return start(ticket, **kwargs)
        finally:
            issued = None

    def observed_submit(fn, *args, **kwargs):
        generation = issued
        job = dict(generation=generation, submit=now())
        trace["jobs"].append(job)

        def evaluate(*values, **options):
            context.job = job
            job["entry"] = now()
            try:
                return fn(*values, **options)
            finally:
                job["exit"] = now()
                context.job = None

        future = submit(evaluate, *args, **kwargs)
        job["submitted"] = now()
        # The done callback stays on the executor side. Never touch RNA here.
        def completed(result):
            job.update(done=now(), canceled=result.cancelled())

        future.add_done_callback(completed)
        return future

    def observed_poll():
        active = runtime.analysis_active
        if active is not None:
            trace["polls"].append(dict(start=now(), generation=active.ticket.generation,
                                       ready=active.future.done()))
        return poll()

    def observed_display(keys):
        trace["redraws"].append(now())
        return display(keys)

    for owner, field, observer in (
        (runtime, "_start", observed_start), (runtime.analysis_executor, "submit", observed_submit),
        (runtime, "_poll_analysis_once", observed_poll), (runtime, "on_display", observed_display),
    ):
        stack.enter_context(patch.object(owner, field, observer))

    def measure(owner, field):
        original = getattr(owner, field)

        def observe(*args, **kwargs):
            job = getattr(context, "job", None)
            if job is None:
                return original(*args, **kwargs)
            begin = now()
            try:
                return original(*args, **kwargs)
            finally:
                job.setdefault("components", []).append([field, begin, now()])

        stack.enter_context(patch.object(owner, field, observe))

    for field in ("_encode", "_black", "_toning", "_decode", "appearance_from_rgb"):
        measure(kernel.PreparedGrade, field)
    measure(kernel.PreparedTone, "apply")
    for field in ("apply_warp", "_regional", "_saturate", "expose", "output_rgb", "_mapped_chart"):
        measure(module, field)
    measure(module.analysis.white_target, "select")
    for field in ("_plot_samples", "bin_colors", "_splat_components", "trace_rgba"):
        measure(module.analysis, field)
    measure(module.appearance_scope, "features")
    measure(module.appearance_scope, "_trace")
    measure(module.appearance_scope, "saturation_coordinates")


@contextmanager
def observe(nodes, grade, key, trace):
    """Join draws to the original producing receipt, even while demand advances."""
    import gpu

    ui = nodes.vectorscope_ui
    runtime = ui._runtime
    draw = ui.display.draw
    draw_trace = ui.display._draw_trace
    pointer = ui._interaction.pointer_event
    timing = runtime.timing
    cache = {}
    inputs = runtime._input_analyses[key]
    samples = runtime.samples[inputs[0].capture_signature]
    trace.update(source_hash=digest(samples), dimensions=list(samples.shape[:2]),
                 initial=ticket_fields(inputs[0]), initial_demand=ticket_fields(runtime.demand(key)),
                 accepted=[], moves=[], draws=[], timings=[],
                 tasks=[], jobs=[], turns=[], polls=[], refresh=[], redraws=[], events=[], captures=[])
    appearance_producer = inputs[0].generation
    current_draw = None

    def content(name, array):
        if name not in cache or cache[name][0] is not array:
            cache[name] = array, digest(array)
        return cache[name][1]

    def record(stage, start, end, ticket, details):
        nonlocal appearance_producer
        derived = ticket.key != key
        if stage == "publish" and derived:
            appearance_producer = runtime._input_analyses[key][0].generation
        if stage in ("publish", "request") or trace["detailed"]:
            event = dict(stage=stage, start=start, end=end, derived=derived,
                         generation=ticket.generation, current=details.get("current"))
            if stage == "request":
                event.update(ticket_fields(ticket), edit=len(trace["accepted"])-1)
            if stage == "publish":
                event["producer"] = appearance_producer if derived else ticket.generation
            trace["timings"].append(event)
        if timing is not None:
            timing(stage, start, end, ticket, details)

    def observed_draw(region, box, state, editor, stage, *args, **kwargs):
        nonlocal current_draw
        if key != editor or state is None:
            return draw(region, box, state, editor, stage, *args, **kwargs)
        info = dict(start=now(), status=state.status, appearance_status=state.appearance_status,
                    held=kwargs.get("active_ring") if kwargs.get("ring_held") else None)
        current_draw = info
        try:
            result = draw(region, box, state, editor, stage, *args, **kwargs)
            info["end"] = now()
        finally:
            current_draw = None
        if state.warp is not None and hasattr(state.warp, "drag"):
            info["reduced"] = True
            if (state.status == "current"
                    or info["held"] is not None and info["held"] != state.warp.drag.band):
                raise RuntimeError("Reduced Warp result presented as complete or for the wrong ring")
        if state.tone_histogram is not None:
            info["histogram"] = content("histogram", state.tone_histogram)
        ticket = state.preview_ticket
        info["preview"] = ticket is not None
        if ticket is not None:
            info["producer"] = ticket.generation
            info["appearance_producer"] = ticket.generation if stage == "TONE" else None
        else:
            receipt = runtime._input_analyses.get(key)
            retained = runtime._warp_previews.get(key)
            if retained is not None and state.warp is retained[1]:
                receipt = retained
            info["producer"] = None if receipt is None else receipt[0].generation
            info["appearance_producer"] = appearance_producer
        info["demand"] = runtime._scope_state(key).generation
        trace["draws"].append(info)
        return result

    def observed_trace(rect, data, plot_key, **kwargs):
        if current_draw is None:
            return draw_trace(rect, data, plot_key, **kwargs)
        name = "linear" if plot_key == key else plot_key[1]
        cached = ui.display._TEXTURES.get(plot_key)
        upload = cached is None or cached[0] is not data
        start = now()
        if upload and trace["detailed"]:
            texture = gpu.types.GPUTexture

            def timed_texture(*values, **options):
                begin = now()
                value = texture(*values, **options)
                current_draw["texture_ns"] = now() - begin
                return value

            with patch.object(gpu.types, "GPUTexture", timed_texture):
                result = draw_trace(rect, data, plot_key, **kwargs)
        else:
            result = draw_trace(rect, data, plot_key, **kwargs)
        current_draw.update(trace_start=start, trace_end=now(), upload=upload)
        current_draw[name] = content(name, data)
        return result

    def observed_pointer(window, event):
        if event.type not in ("MOUSEMOVE", "LEFTMOUSE"):
            return pointer(window, event)
        observed = dict(start=now(), kind=event.type, value=event.value,
                        x=event.mouse_x, y=event.mouse_y)
        trace["events"].append(observed)
        result = pointer(window, event)
        observed.update(end=now(), consumed=bool(result))
        return result

    changed = {"linear": "_linear_changed", "tone": "_tone_changed",
               "warp": "_grade_settings_changed", "ring": "_grade_settings_changed",
               "output": "_output_changed"}[trace["control"]]
    notify = getattr(nodes, changed)

    def observed_edit(settings, context):
        if settings.as_pointer() in nodes._syncing:
            return notify(settings, context)
        begin = now()
        fields = trace["fields"]
        event = dict(start=begin, values=[float(getattr(settings, name)) for name in fields],
                     event=len(trace["events"])-1)
        trace["accepted"].append(event)
        try:
            return notify(settings, context)
        finally:
            event["end"] = now()

    create = runtime.create_job
    trace["recaptures"] = []

    def observed_create(*args, **kwargs):
        trace["recaptures"].append(now())
        return create(*args, **kwargs)

    with ExitStack() as stack:
        for owner, field, observer in (
            (ui.display, "draw", observed_draw), (ui.display, "_draw_trace", observed_trace),
            (runtime, "create_job", observed_create),
            (runtime, "timing", record), (ui._interaction, "pointer_event", observed_pointer),
            (nodes, changed, observed_edit),
        ):
            stack.enter_context(patch.object(owner, field, observer))
        if trace["detailed"]:
            _host(stack, nodes, key, trace)
            _scheduler(stack, nodes, trace)
            _analysis(stack, ui, trace)
        yield
        final = runtime.demand(key)
        if (final is None or trace["recaptures"] or runtime.samples.get(final.capture_signature) is not samples
                or digest(samples) != trace["source_hash"]
                or final.source_generation != inputs[0].source_generation
                or any(job["stage"] in ("direct_readback", "snapshot") for job in trace["timings"])):
            raise RuntimeError("Warmed measurement replaced its cached source")
        if (runtime.payloads[key].settings != nodes._scope_grade_settings(grade)
                or runtime.payloads[key].output_settings != nodes._output_settings(grade)):
            raise RuntimeError("Final observed settings differ from the authored Grade")
        trace["final"] = ticket_fields(final)
