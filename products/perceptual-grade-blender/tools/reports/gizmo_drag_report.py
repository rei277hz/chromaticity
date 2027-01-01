"""Correlate accepted Gizmo inputs, work, draws and plot-region X11 samples."""

from collections import Counter, defaultdict
from itertools import pairwise
from math import ceil
from pathlib import Path
from statistics import mean, median
import argparse
import json


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return dict(count=len(ordered), mean=mean(ordered), p50=median(ordered),
                p95=ordered[ceil(len(ordered)*.95)-1], maximum=ordered[-1])


def _status(draw, plot):
    return draw["appearance_status" if plot == "appearance" else "status"]


def _producer(draw, plot):
    return draw["appearance_producer" if plot == "appearance" else "producer"]


def _changes(trial, plot):
    previous = None
    for row in trial["draws"]:
        if plot not in row:
            previous = None
            continue
        data = row["held"], row[plot]
        if previous is not None and previous[0] == data[0] and previous != data:
            yield row
        previous = data


def _overtaken_plots(trial, plot):
    """Published producers displaced by a newer preview and never drawn during motion."""
    publications = iter(e for e in trial["timings"] if e["stage"] == "publish"
                        and e["derived"] == (plot == "appearance"))
    pending = next(publications, None)
    published = None
    drawn = set()
    displaced = set()
    for row in trial["draws"]:
        if row["end"] >= trial["release"] or plot not in row:
            continue
        while pending is not None and pending["end"] <= row["start"]:
            published = pending["producer"]
            pending = next(publications, None)
        generation = _producer(row, plot)
        drawn.add(generation)
        if (row.get("preview") and row["start"] >= trial["start"]
                and published is not None and generation > published):
            displaced.add(published)
    return sorted(displaced - drawn)


def _move_times(trial):
    """Use FIFO input times only where motion counts and ordering agree."""
    motion = [(i, e) for i, e in enumerate(trial["events"]) if e["kind"] == "MOUSEMOVE"]
    if len(motion) != len(trial["moves"]):
        return {}
    sent = {}
    for (i, e), (due, ns) in zip(motion, trial["moves"], strict=True):
        if not due <= ns <= e["start"] or not e["consumed"]:
            return {}
        sent[i] = ns
    return sent


def screen_updates(trial, plot):
    """Count a pixel change only after a distinct completed draw of the same plot."""
    start, end = trial["start"], trial["release"]
    index = 2 + trial["plots"].index(plot)
    captures = trial["captures"]
    if not any(c[1] <= start for c in captures) or not any(c[0] >= end for c in captures):
        raise ValueError("Missing X11 baseline or release observations")
    changes = list(_changes(trial, plot))
    delivered = []
    last = None
    pending = []
    cursor = 0
    unmatched = ambiguous = 0
    for c in captures:
        if (last is not None and c[0] < last[1]) or c[1] < c[0]:
            raise ValueError("Unordered X11 captures")
        while cursor < len(changes) and changes[cursor]["end"] <= c[0]:
            pending.append(changes[cursor])
            cursor += 1
        if c[1] <= start:
            pending.clear()
        elif c[1] <= end and last is not None and last[index] != c[index]:
            # XGetImage can straddle a draw. Don't attribute that observation
            # to a previous candidate, or count one draw twice.
            if cursor < len(changes) and changes[cursor]["end"] <= c[1]:
                ambiguous += 1
                while cursor < len(changes) and changes[cursor]["end"] <= c[1]:
                    cursor += 1
            elif len(pending) == 1 and pending[0]["end"] >= start:
                draw = pending[0]
                delivered.append(dict(ns=c[1], previous_start=last[0], draw=draw["end"],
                                      status=_status(draw, plot),
                                      generation=_producer(draw, plot), palette=c[index]))
            elif pending:
                ambiguous += 1
            else:
                unmatched += 1
            pending.clear()
        last = c
    return delivered, unmatched, ambiguous


def _input_tickets(trial):
    # The demand can already have been reissued when observation starts.
    # The Appearance consumer has its own independent generation counter.
    yield trial["initial"]
    yield trial["initial_demand"]
    yield from (t for t in trial["timings"] if t["stage"] == "request" and not t.get("derived"))


def cadence(trial, plot):
    start, end = trial["start"], trial["release"]
    if not start < trial["deadline"] <= end:
        raise ValueError("Invalid drag window")
    duration = (end-start)/1e9
    for row in trial["draws"]:
        if row.get("preview") and (
                row["start"] >= end or plot not in row or _status(row, plot) != "preview"
                or _producer(row, plot) != row["demand"]):
            raise ValueError(f"Invalid {plot} preview receipt")
    updates, unmatched, ambiguous = screen_updates(trial, plot)
    draws = [d for d in _changes(trial, plot) if start <= d["end"] < end]
    stamps = [entry["ns"] for entry in updates]
    # A dependent Stack can re-observe and republish an equivalent demand
    # after the first correct draw. Verify both the displayed receipt and
    # the demand against the authored endpoint, independently of that reissue.
    final = trial["final"]
    equivalent = {final["generation"]}
    for ticket in _input_tickets(trial):
        if all(ticket[k] == final[k] for k in ("analysis", "source", "capture")):
            equivalent.add(ticket["generation"])
    settled = next((row for row in trial["draws"]
                    if row["start"] >= max(end, trial["accepted"][-1]["start"])
                    and row["demand"] in equivalent and _producer(row, plot) in equivalent
                    and row["held"] is None and _status(row, plot) == "current" and plot in row), None)
    if settled is None:
        raise ValueError(f"Final {plot} never converged to the released settings")
    # The disk from the last provisional Warp result can already be exact.
    # Compare its data with the settled draw without changing its status.
    released = next(row for row in trial["draws"] if row["start"] >= end
                    and row["held"] is None and plot in row)
    producers = [_producer(d, plot) for d in trial["draws"]
                 if plot in d and _producer(d, plot) is not None]
    changes = [e["start"] for e in trial["accepted"] if start <= e["start"] < end]
    captures = [c for c in trial["captures"] if start <= c[0] and c[1] < end]
    gaps = [(b-a)/1e6 for a, b in pairwise(stamps)]
    requested = (trial["deadline"]-start)/1e9
    within = sum(ns <= trial["deadline"] for ns in stamps)
    return dict(seconds=duration, inputs=len(changes), input_hz=len(changes)/duration,
                sent_hz=len(trial["moves"])/duration, distinct_draws=len(draws),
                overtaken_plots=_overtaken_plots(trial, plot),
                draw_fps=len(draws)/duration, confirmed=len(stamps), fps=len(stamps)/duration,
                fixed_window_fps=within/requested, release_delay_ms=(duration-requested)*1000,
                draw_status=dict(Counter(_status(d, plot) for d in draws)),
                status=dict(Counter(u["status"] for u in updates)), deliveries=updates,
                unmatched=unmatched, ambiguous=ambiguous, gaps_ms=stats(gaps),
                draw_to_sample_ms=stats((u["ns"]-u["draw"])/1e6 for u in updates),
                capture_gaps_ms=stats((b[0]-a[0])/1e6 for a, b in pairwise(captures)),
                first_ms=(stamps[0]-start)/1e6 if stamps else None,
                longest_stall_ms=max((b-a)/1e6 for a, b in pairwise([start, *stamps, end])),
                producer_reversals=sum(a > b for a, b in pairwise(producers)),
                screen_reversals=sum(a["generation"] > b["generation"] for a, b in pairwise(updates)),
                release_matches_final=released[plot] == settled[plot],
                release_draw_ms=(released["end"]-end)/1e6,
                settle_demand=settled["demand"], settle_draw_ms=(settled["end"]-end)/1e6)


def _turns_between(turns, start, stop, *, immediate=False):
    """Partition a wait at actual scheduler entries, without charging gaps as task CPU."""
    # The CPU worker can finish inside the host task that collects it.
    entries = [t for t in turns if start <= t["start"] <= stop or t["start"] < start <= stop <= t["end"]]
    # A refresh dispatch has no selecting timer entry. Its own work starts
    # at the request unless another callback intervened.
    fallback = start if immediate and not entries else stop
    first = max(start, entries[0]["start"]) if entries else fallback
    selecting = entries[-1] if entries and not immediate else None
    selected = max(start, selecting["start"]) if selecting else fallback
    check = selecting.get("plot_check") if selecting else None
    paired = check is not None and check["start"] <= stop <= check["end"]
    skipped = entries if immediate else entries[:-1]
    return dict(
        until_turn=(first-start)/1e6,
        deferred=(selected-first)/1e6,
        dispatch=(stop-selected)/1e6,
        skipped=[(t["plot"], t["selected"], t["owed"]) for t in skipped],
        paired=paired, paired_with=selecting["selected"] if paired else None,
        task_ms=(sum(t["task_end"]-t["task_start"] for t in skipped if t["selected"])
                 + sum(t["retirement"]["task_end"]-t["retirement"]["task_start"]
                       for t in skipped if "retirement" in t)
                 + sum(t["plot_check"]["end"]-t["plot_check"]["start"]
                       for t in skipped if "plot_check" in t))/1e6,
    )


def _elapsed(markers):
    result = {}
    for (_, start), (name, end) in pairwise(markers.items()):
        if end < start:
            raise ValueError(f"Reversed pipeline interval {name}")
        result[name] = (end-start)/1e6
    return result


def _host_intervals(trial):
    for field in ("turns", "refresh", "events"):
        for e in trial[field]:
            yield field, e["start"], e["end"]
    for name, start, end in trial["host"]:
        # Grade parameter publication is nested inside a scheduler turn.
        if name in {"observe_scheduled_work", "collect_viewer_receipts"}:
            yield "timer_edges", start, end
    yield from _region_spans(trial["regions"])


def _partition(intervals, start, end):
    """Charge overlapping wall time once to the outermost observed host span."""
    result = Counter()
    cursor = start
    for name, a, b in intervals:
        if a >= end:
            break
        if b <= cursor:
            continue
        result[name] += min(b, end)-max(a, cursor)
        cursor = min(b, end)
    result["unobserved"] = end-start-sum(result.values())
    return {name: ns/1e6 for name, ns in result.items()}


def pipeline(trial, plot, deliveries=()):
    """Join the *producer*, which may differ from both current and derived demand."""
    requests = {}
    routes = {}
    publications = {}
    for event in trial["timings"]:
        if event["stage"] == "request":
            requests.setdefault(event["generation"], event)
        elif event["stage"] == "route_signature":
            routes.setdefault(event["generation"], event["start"])
        elif event["stage"] == "publish" and event["derived"] == (plot == "appearance"):
            publications.setdefault(event["producer"], event)
    tasks = {e["generation"]: e for e in trial["tasks"]}
    samples = {u["draw"]: u["ns"] for u in deliveries}
    host = sorted(_host_intervals(trial), key=lambda row: (row[1], -row[2]))
    sent = _move_times(trial) if "moves" in trial else {}
    paths = []
    skipped = Counter()
    for job in trial["jobs"]:
        generation = job["generation"]
        request = requests.get(generation)
        if request is None or request["edit"] < 0:
            skipped["before_input"] += 1
            continue
        edit = request["edit"]
        if edit < trial.get("warmup", 0):
            skipped["warmup"] += 1
            continue
        publication = publications.get(generation)
        # Native drags can display a finished job before collection. The
        # isolated RNA benchmark still measures the first published trace.
        draw = None
        if "assignments" not in trial:
            draw = next((d for d in trial["draws"] if d.get("preview") and plot in d
                         and _producer(d, plot) == generation), None)
        early = draw is not None
        if publication is None and not early:
            skipped["cancelled" if job.get("canceled") else "unpublished"] += 1
            continue
        if not early:
            draw = next((d for d in trial["draws"] if plot in d and not d.get("preview")
                         and d["start"] >= publication["end"] and _producer(d, plot) == generation), None)
        if draw is None:
            skipped["never_drawn"] += 1
            continue
        task = tasks[generation]
        if any(task[k] != request[k] for k in ("analysis", "source", "capture")):
            raise ValueError("Mismatched analysis ticket")
        # A Future can finish inside the call to done(). Use the last poll before
        # the matching publication and require a known non-overlapping interval.
        polls = [p for p in trial["polls"] if p["generation"] == generation
                 and (publication is None or p["start"] <= publication["start"])]
        poll = (polls[-1]["start"] if polls and polls[-1]["ready"]
                and polls[-1]["start"] >= job["exit"] else None)
        if poll is None and not early:
            skipped["uncertain_poll"] += 1
            continue
        accepted = trial["accepted"][edit]
        start = trial["assignments"][edit] if "assignments" in trial else accepted["start"]
        immediate = task.get("immediate", False)
        wait_start = _turns_between(trial["turns"], request["start"], task["start"], immediate=immediate)
        trace_end = draw["end"] if plot == "histogram" else draw["trace_end"]
        markers = dict(
            edit=start, before_route=routes[generation], request_work=request["start"],
            queued=task["start"], submission=job["submit"], executor=job["entry"],
            worker=job["exit"],
        )
        if early:
            markers.update(preview_wait=draw["start"])
        else:
            markers.update(poll_wait=poll, publication=publication["end"], redraw_wait=draw["start"])
        markers.update(draw_to_trace=trace_end, draw_tail=draw["end"])
        path = dict(producer=generation, edit=edit, demand=draw["demand"],
                    status=_status(draw, plot), preview=early,
                    publication_current=None if publication is None else publication["current"],
                    during_drag=draw["end"] < trial.get("release", trial.get("end")),
                    immediate=immediate, queue=wait_start, phases_ms=_elapsed(markers),
                    edit_to_trace_ms=(trace_end-start)/1e6, edit_to_draw_ms=(draw["end"]-start)/1e6)
        if poll is not None:
            path.update(poll=_turns_between(trial["turns"], job["exit"], poll),
                        worker_to_poll_ms=(poll-job["exit"])/1e6, earlier_polls=len(polls)-1,
                        poll_host_ms=_partition(host, job["exit"], poll))
            if early:
                if poll < draw["end"]:
                    raise ValueError("Preview followed collection")
                path["preview_to_poll_ms"] = (poll-draw["end"])/1e6
        if early and publication is not None:
            if publication["start"] < draw["end"]:
                raise ValueError("Preview followed publication")
            path["preview_to_publication_ms"] = (publication["end"]-draw["end"])/1e6
        event = accepted.get("event")
        if event in sent:
            observed = trial["events"][event]["start"]
            path["move_to_event_ms"] = (observed-sent[event])/1e6
            path["event_to_edit_ms"] = (start-observed)/1e6
        if draw["end"] in samples:
            path["edit_to_screen_ms"] = (samples[draw["end"]]-start)/1e6
            if event in sent:
                path["move_to_screen_ms"] = (samples[draw["end"]]-sent[event])/1e6
        paths.append(path)
    return dict(paths=paths, skipped=dict(skipped), requests=len(requests), jobs=len(trial["jobs"]),
                cached_publications=len(publications.keys()-tasks.keys()))


def _grouped(entries):
    groups = defaultdict(list)
    for name, value in entries:
        groups[name].append(value)
    return {name: stats(values) for name, values in groups.items()}


def summarize_paths(paths):
    report = dict(count=len(paths),
                  previews=sum(p.get("preview", False) for p in paths),
                  phases_ms=_grouped(item for p in paths for item in p["phases_ms"].items()),
                  edit_to_trace_ms=stats(p["edit_to_trace_ms"] for p in paths),
                  edit_to_draw_ms=stats(p["edit_to_draw_ms"] for p in paths),
                  edit_to_screen_ms=stats(p["edit_to_screen_ms"] for p in paths
                                          if "edit_to_screen_ms" in p))
    for key in ("move_to_event_ms", "event_to_edit_ms", "move_to_screen_ms",
                "worker_to_poll_ms", "preview_to_poll_ms", "preview_to_publication_ms"):
        report[key] = stats(p[key] for p in paths if key in p)
    spans = [p["poll_host_ms"] for p in paths if "poll_host_ms" in p]
    names = sorted({name for span in spans for name in span})
    report["poll_host_ms"] = _grouped((name, span.get(name, 0.)) for span in spans for name in names)
    for key in ("poll", "queue"):
        waits = [p[key] for p in paths if key in p]
        report[key] = dict(
            count=len(waits),
            ms=_grouped((name, w[name]) for w in waits for name in
                        ("until_turn", "deferred", "dispatch", "task_ms")),
            skipped=dict(Counter(f"{state}/{selected}/{owed}" for w in waits
                                 for state, selected, owed in w["skipped"])),
            deferred_count=sum(bool(w["skipped"]) for w in waits),
            paired_count=sum(w["paired"] for w in waits),
            paired_with=dict(Counter(w["paired_with"] for w in waits if w["paired"])),
        )
    return report


def _region_spans(markers):
    starts = {}
    for name, event, ns in markers:
        if event in ("PRE_VIEW", "pre"):
            starts[name] = ns
        elif event in ("POST_PIXEL", "post") and name in starts:
            yield name, starts.pop(name), ns


def _viewport_spans(trial):
    """Split a single viewport draw. Never bridge another edit or graph update."""
    graph = pre = post = None
    edits = [e["start"] for e in trial["accepted"]]
    for area, stage, stamp in trial["regions"]:
        if not trial["start"] <= stamp < trial["release"]:
            continue
        if area == "depsgraph":
            graph = stamp if stage == "post" else None
        elif area == "viewport":
            if stage == "PRE_VIEW":
                if graph is not None and not any(graph < e <= stamp for e in edits):
                    yield "graph_to_view", (stamp-graph)/1e6
                graph, pre, post = None, stamp, None
            elif stage == "POST_VIEW":
                post = stamp
            elif stage == "POST_PIXEL" and pre is not None:
                yield "viewport", (stamp-pre)/1e6
                if post is not None:
                    yield "view", (post-pre)/1e6
                    yield "pixels", (stamp-post)/1e6
                pre = post = None


def redraw_metrics(trial):
    start, stop = trial["start"], trial["release"]
    jobs = [running for ns, running in trial["compilation"] if start <= ns < stop]
    return dict(
        spans_ms=_grouped(_viewport_spans(trial)),
        invalidations=sum(start <= ns < stop for ns, *_ in trial["invalidations"]),
        bake_mode_changes=sum(start <= ns < stop and old != new
                              for ns, _, old, _, new in trial["bake_modes"]),
        compilation_samples=len(jobs), compilation_active=sum(jobs),
        gate_blocks=dict(Counter(reason for ns, reason in trial["gate_blocks"] if start <= ns < stop)),
        calls=dict(Counter(name for name, a, _ in trial["host"] if start <= a < stop)),
    )


def observations(trials):
    """Summarize nested timings separately. None are additional pipeline costs."""
    samples = []

    def measure(name, value):
        samples.append((name, value/1e6))

    for trial in trials:
        if not trial["detailed"]:
            continue
        start = trial["assignments"][trial["warmup"]] if "assignments" in trial else trial["start"]
        stop = trial["end"] if "assignments" in trial else trial["release"]
        for field in ("refresh", "turns", "events", "accepted", "draws"):
            events = [e for e in trial[field] if start <= e["start"] < stop]
            for a, b in pairwise(events):
                measure(field+"_interval", b["start"]-a["start"])
                if a.get("delay") is not None:
                    measure(field+"_requested", a["delay"]*1e9)
                    measure(field+"_overrun", b["start"]-a["end"]-a["delay"]*1e9)
            for e in events:
                measure(field+"_wall", e["end"]-e["start"])
                if e.get("selected"):
                    measure("task_"+e["selected"], e["task_end"]-e["task_start"])
                if "retirement" in e:
                    poll = e["retirement"]
                    measure("task_retirement", poll["task_end"]-poll["task_start"])
                if "plot_check" in e:
                    measure("plot_check", e["plot_check"]["end"]-e["plot_check"]["start"])
                if e.get("upload"):
                    measure("upload_trace", e["trace_end"]-e["trace_start"])
                    if "texture_ns" in e:
                        measure("texture", e["texture_ns"])
                elif "trace_end" in e:
                    measure("cached_trace", e["trace_end"]-e["trace_start"])
        for name, a, b in trial["host"]:
            if start <= a < stop:
                measure(name, b-a)
        for name, a, b in _region_spans(row for row in trial["regions"] if start <= row[2] < stop):
            measure(name, b-a)
        for e in trial["timings"]:
            if start <= e["start"] < stop and e["stage"] not in ("request", "draw"):
                measure(e["stage"], e["end"]-e["start"])
        for job in trial["jobs"]:
            if not start <= job["submit"] < stop or "exit" not in job:
                continue
            # Sum repeated calls per job, including the disk and held Warp band.
            totals = Counter()
            for name, a, b in job.get("components", []):
                totals[name] += b-a
            for name, ns in totals.items():
                measure(name, ns)
            if "done" in job:
                measure("exit_to_callback", job["done"]-job["exit"])
    return _grouped(samples)


def _legacy(trial):
    joined = pipeline(trial, "appearance")
    paths = joined["paths"]
    expected = len(trial["assignments"])
    if len(trial["accepted"]) != expected or not paths or paths[-1]["edit"] != expected-1:
        raise ValueError("Missing final legacy edit")
    if not trial["stream"] and [p["edit"] for p in paths] != list(range(trial["warmup"], expected)):
        raise ValueError("Missing isolated edit measurements")
    if paths[-1]["status"] != "current" or (not trial["stream"] and
            any(p["status"] != "current" for p in paths)):
        raise ValueError("Legacy edit did not match current Appearance")
    return dict(joined=joined, pipeline=summarize_paths(paths), inputs=expected-trial["warmup"],
                status=dict(Counter(p["status"] for p in paths)), final_ms=paths[-1]["edit_to_trace_ms"],
                spans_ms=observations([trial]))


def dispatch_metrics(trials):
    """Include every submission during native motion, even if it had no displayed result."""
    duration = busy = submitted = immediate = overtaken = 0
    queue, age = [], []
    eligible = ready = 0
    eligible_ms = []
    rasters = Counter()
    for trial in trials:
        if not trial["detailed"]:
            continue
        start, stop = trial["start"], trial["release"]
        duration += stop - start
        tasks = {t["generation"]: t for t in trial["tasks"]}
        requests = {}
        for event in trial["timings"]:
            if event["stage"] == "request":
                requests.setdefault(event["generation"], event)
        for job in trial["jobs"]:
            if "entry" in job and "exit" in job:
                busy += max(0, min(stop, job["exit"]) - max(start, job["entry"]))
            if not start <= job["submit"] < stop:
                continue
            task = tasks[job["generation"]]
            submitted += 1
            immediate += task.get("immediate", False)
            if trial.get("control") in ("warp", "ring") and "exit" in job:
                rasters[sum(name == "trace_rgba" for name, *_ in job.get("components", []))] += 1
            draw = next((d for d in trial["draws"] if job["submit"] < d["start"] < stop), None)
            if (draw is not None and draw.get("demand") == job["generation"]
                    and not any(job["submit"] < e["start"] < draw["start"] for e in trial["accepted"])):
                eligible += 1
                ready += draw.get("producer") == job["generation"]
                if job.get("done") is not None and not job.get("canceled"):
                    eligible_ms.append((job["done"]-job["submit"])/1e6)
            request = requests.get(job["generation"])
            if request is None or request["edit"] < 0:
                continue
            edit = request["edit"]
            queue.append((task["start"]-request["start"])/1e6)
            age.append((job["submit"]-trial["accepted"][edit]["start"])/1e6)
            overtaken += any(e["start"] <= job["submit"] for e in trial["accepted"][edit+1:])
    return dict(submitted=submitted, immediate=immediate, matched=len(age), overtaken=overtaken,
                next_draw=ready, eligible=eligible, eligible_ms=stats(eligible_ms),
                warp_rasters=dict(rasters),
                queue_ms=stats(queue), edit_age_ms=stats(age), busy_ms=busy/1e6,
                duration_ms=duration/1e6, worker_percent=100*busy/duration if duration else None)


def verify_current(trial, plot):
    """A reissued generation can match by content, including the source capture."""
    tickets = {t["generation"]: t for t in _input_tickets(trial)}
    for row in trial["draws"]:
        if plot not in row or _status(row, plot) != "current":
            continue
        demand = tickets.get(row["demand"])
        receipt = tickets.get(_producer(row, plot))
        if (row.get("preview") or row.get("reduced") or demand is None or receipt is None
                or any(demand[k] != receipt[k] for k in ("source", "capture", "analysis"))):
            raise ValueError(f"Unverified current {plot} result")


def summarize_session(session):
    detailed = (True,) if session["profile"] == "smoke" else (True, False, True)
    controls = ("tone", "linear", "warp", "ring", "output")
    if (not session["completed"] or session["process_returncode"] != 0
            or [(t["control"], t["detailed"]) for t in session["trials"]]
            != [(name, mode) for name in controls for mode in detailed]):
        raise ValueError("Missing or incomplete gesture sessions")
    stack, view = session["session"].split("_")
    if (view.upper() != session["shading"] or stack not in {"grade", "stack"}
            or [t["stream"] for t in session["legacy"]] != ([False, True] if view == "material" else [])):
        raise ValueError("Inconsistent workload")
    by_control = {}
    for name in controls:
        trials = [t for t in session["trials"] if t["control"] == name]
        plots = {}
        expected_plots = {"tone": ["appearance", "histogram"], "ring": ["warp"]}.get(name, [name])
        if any(t["plots"] != expected_plots for t in trials):
            raise ValueError(f"Unexpected plot selection for {name}")
        for plot in trials[0]["plots"]:
            runs = []
            paths = []
            for trial in trials:
                if (trial["recaptures"] or trial["initial"]["capture"] != trial["final"]["capture"]
                        or trial["initial"]["source"] != trial["final"]["source"]
                        or any(digest not in session["palettes"]
                               for c in trial["captures"] for digest in c[2:])):
                    raise ValueError("Missing screen data or changed plot source")
                verify_current(trial, plot)
                run = cadence(trial, plot)
                run["detailed"] = trial["detailed"]
                if trial["detailed"]:
                    result = pipeline(trial, plot, run["deliveries"])
                    run["joined"] = result
                    paths.extend(p for p in result["paths"] if p["during_drag"])
                runs.append(run)
            plots[plot] = dict(
                runs=runs, pipeline=summarize_paths(paths),
                medians={k: median(r[k] for r in runs) for k in (
                    "fps", "draw_fps", "fixed_window_fps", "input_hz", "sent_hz", "settle_draw_ms")},
                gaps_ms=stats((b["ns"]-a["ns"])/1e6 for r in runs
                              for a, b in pairwise(r["deliveries"])),
                first_ms=stats(r["first_ms"] for r in runs if r["first_ms"] is not None),
                detailed_fps=mean(r["fps"] for r in runs if r["detailed"]),
                light_fps=next((r["fps"] for r in runs if not r["detailed"]), None),
            )
        by_control[name] = dict(plots=plots, spans_ms=observations(trials),
                                redraw=[redraw_metrics(t) for t in trials if t["detailed"]],
                                dispatch=dispatch_metrics(trials))
    legacy = {"stream" if t["stream"] else "isolated": _legacy(t) for t in session["legacy"]}
    return dict(controls=by_control, legacy=legacy,
                source_hashes=sorted({t["source_hash"] for t in session["trials"]+session["legacy"]}),
                dimensions=sorted({tuple(t["dimensions"]) for t in session["trials"]+session["legacy"]}))


def summarize(sessions):
    expected = {n+"_"+v for n in ("grade", "stack") for v in ("material", "solid")}
    if len(sessions) != 4 or {s["session"] for s in sessions} != expected:
        raise ValueError("Expected four different Shading scenarios")
    for key in ("extension_sha256", "profile", "run_id", "blender", "renderer", "other_editor"):
        if len({s[key] for s in sessions}) != 1:
            raise ValueError(f"Different {key} in the same report")
    return {s["session"]: summarize_session(s) for s in sessions}


def _number(x):
    return "—" if x is None else f"{x:.2f}"


def _table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + " --- |"*len(headers))
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    lines.append("")


def _value(summary, key, stat="mean"):
    entry = summary.get(key)
    return _number(entry[stat] if entry else None)


def _controls(results):
    for scenario, result in results.items():
        for name, control in result["controls"].items():
            yield scenario, name, control


def _plots(results):
    for scenario, name, control in _controls(results):
        for plot, data in control["plots"].items():
            yield scenario, name, plot, data


def overview(sessions, results, view, output):
    """Pool elapsed time and eligible jobs across both scenes, once per gesture."""
    trials = [t for s in sessions if s["session"].endswith("_"+view) for t in s["trials"]
              if (t["control"] == "output") == output]
    runs = [r for s, name, plot, data in _plots(results)
            if s.endswith("_"+view) and (name == "output") == output and plot != "histogram"
            for r in data["runs"]]
    seconds = sum(r["seconds"] for r in runs)
    dispatch = dispatch_metrics(trials)
    return dict(seconds=seconds, edits=sum(r["inputs"] for r in runs)/seconds,
                fps=sum(r["confirmed"] for r in runs)/seconds,
                reversals=sum(r["screen_reversals"] for r in runs),
                eligible=dispatch["eligible"], misses=dispatch["eligible"]-dispatch["next_draw"],
                job_ms=dispatch["eligible_ms"])


def markdown(sessions, results):
    first = sessions[0]
    lines = [
        "# Shading Gizmo drag timing", "",
        f"Blender {first['blender']} on {first['renderer']}. Profile {first['profile']}, "
        f"run `{first['run_id']}`. Extension SHA-256 `{first['extension_sha256']}`.", "",
        f"The second Shading area uses the {'Shader' if first['other_editor'] == 'node' else 'blank Text'} "
        "Editor. The installed extension never changes that layout.", "",
        "Each gesture moved an actual control in the installed extension. Grade and Stack refer "
        "to editing the same Grade alone or with a dependent Stack. Material uses Material Preview. "
        "The ring gesture holds the Midtones Toning slice. All timings are wall milliseconds.", "",
        "## Visible plot updates during motion", "",
        "FPS pools confirmed changes over the full drag time in both scenes. Grade counts Linear, "
        "Tone distribution, Warp Red and Warp Midtones. The separate histogram shares the Tone job. "
        "Misses and job times use the instrumented submissions eligible for the next draw.", "",
    ]
    rows = []
    for view in ("solid", "material"):
        for output in (False, True):
            data = overview(sessions, results, view, output)
            rows.append((view, "Output" if output else "Grade", _number(data["edits"]),
                         _number(data["fps"]), _value(data, "job_ms", "p50"),
                         f"{data['misses']}/{data['eligible']}", data["reversals"]))
    _table(lines, ("View", "Gestures", "Edits/s", "FPS", "Job p50", "Missed next draw", "Screen reversals"), rows)
    lines.extend([
        "## Changed plot delivery", "",
        "FPS counts distinct plot data followed by a change in 48 sampled X11 regions per plot, "
        "divided by elapsed time from first simulated move to release handling. These conservative "
        "observations can miss small updates. They do not measure perceptibility or physical scanout. "
        "Draw FPS counts changed data even without pixel evidence. Repeated redraws, control motion "
        "alone and slice switches do not count. Lagging changes count once and remain labeled.", "",
        "Rates and release-to-current-draw times are medians across trials. Light omits worker and "
        "scheduler instrumentation. Detailed averages the instrumented runs. Gaps pool intervals "
        "within gestures only. Stall includes both edges. Counts are totals across trials. "
        "Early and Current count confirmed changes by status at the time of drawing. "
        "Overtaken counts distinct published results a newer early draw replaced before they "
        "could appear during motion. Reversals count transitions to an older producer, "
        "including cases where the data was identical. Screen reversals count only backward "
        "steps between confirmed X11 changes. Release match compares the first "
        "post-release plot with the final plot by data digest, regardless of status.", "",
    ])
    rows = []
    for scenario, name, plot, data in _plots(results):
        m = data["medians"]
        runs = data["runs"]
        rows.append((scenario, name, plot, _number(m["input_hz"]), _number(m["draw_fps"]),
                     _number(m["fps"]), _number(data["light_fps"]), _number(data["detailed_fps"]),
                     _value(data, "gaps_ms", "p50"), _value(data, "gaps_ms", "p95"),
                     _number(max(r["longest_stall_ms"] for r in runs)), _number(m["settle_draw_ms"]),
                     sum(r["status"].get("preview", 0) for r in runs),
                     sum(r["status"].get("current", 0) for r in runs),
                     sum(len(r["overtaken_plots"]) for r in runs),
                     sum(r["producer_reversals"] for r in runs),
                     sum(r["screen_reversals"] for r in runs),
                     f"{sum(r['release_matches_final'] for r in runs)}/{len(runs)}",
                     sum(r["confirmed"] for r in runs), sum(r["distinct_draws"] for r in runs),
                     sum(r["ambiguous"] for r in runs), sum(r["unmatched"] for r in runs)))
    _table(lines, ("Scene", "Control", "Plot", "Edits/s", "Draw FPS", "FPS", "Light", "Detailed",
                   "Gap p50", "Gap p95", "Stall max", "Settle", "Early", "Current", "Overtaken",
                   "Reversals", "Screen reversals", "Release match", "Confirmed", "Draws", "Ambiguous", "Unmatched"), rows)
    lines.extend(["## Input and first delivery", "",
                  "The first change is timed from motion start. The last columns show mean "
                  "latencies for first draws during instrumented gestures. Simulated moves "
                  "are paired in order only if Blender consumed the same number of events. "
                  "The screen column requires a matched pixel change as well. Times start at "
                  "actual event submission, excluding any skipped 60 Hz input deadlines.", ""])
    _table(lines, ("Scene", "Control", "Plot", "Sent/s", "First p50", "First max", "Move → event",
                   "Event → edit", "Move → sample", "Matches"),
           ((s, n, plot, _number(data["medians"]["sent_hz"]),
             _value(data, "first_ms", "p50"), _value(data, "first_ms", "maximum"),
             _value(data["pipeline"], "move_to_event_ms"), _value(data["pipeline"], "event_to_edit_ms"),
             _value(data["pipeline"], "move_to_screen_ms"),
             (data["pipeline"]["move_to_screen_ms"] or {}).get("count", 0))
            for s, n, plot, data in _plots(results)))
    lines.extend(["## Isolated Input Midtones EV edits", "",
                  "Each row follows a distinct assignment through the matching current Appearance "
                  "Distribution trace. The first two assignments warm the fixture. Means for the "
                  "nonoverlapping intervals add to the mean total. The last interval ends at "
                  "the return of `_draw_trace`. The complete overlay ends later.", ""])
    cases = [(name, value["legacy"]) for name, value in results.items() if value["legacy"]]
    stages = {
        "before_route": "Assignment to route start", "request_work": "Route and request work",
        "queued": "Request to plot task", "submission": "Task to submit",
        "executor": "Submit to worker", "worker": "Worker execution",
        "poll_wait": "Worker exit to poll", "publication": "Poll to Appearance publication",
        "redraw_wait": "Publication to overlay draw", "draw_to_trace": "Draw through trace",
    }
    for name, case in cases:
        isolated = case["isolated"]
        pipe = isolated["pipeline"]
        total = pipe["edit_to_trace_ms"]
        lines.extend([f"### {name}", "",
                      f"{total['count']} measured edits. Mean {total['mean']:.2f} ms, "
                      f"p50 {total['p50']:.2f} ms, p95 {total['p95']:.2f} ms.", ""])
        phase = pipe["phases_ms"]
        _table(lines, ("Interval ranked by mean", "Mean", "Share", "p50", "p95"),
               ((stages[k], _value(phase, k), f"{phase[k]['mean']/total['mean']:.1%}",
                 _value(phase, k, "p50"), _value(phase, k, "p95"))
                for k in sorted(stages, key=lambda key: -phase[key]["mean"])))
        wait = pipe["poll"]
        lines.extend([
            f"After worker exit the first scheduler turn took {_value(wait['ms'], 'until_turn')} ms "
            f"to arrive. Additional turns cost {_value(wait['ms'], 'deferred')} ms, including "
            f"{_value(wait['ms'], 'task_ms')} ms in other tasks. Dispatch inside the polling turn "
            f"took {_value(wait['ms'], 'dispatch')} ms. Preview shared the polling turn for "
            f"{wait['paired_count']}/{pipe['count']} results. Intervening turns by plot readiness, "
            f"selected task and owed task were `{wait['skipped']}`.", "",
        ])
        stream = case["stream"]
        lines.extend([
            f"The separate {stream['inputs']}-edit RNA stream submitted {stream['joined']['jobs']} "
            f"jobs. First draws by status were `{stream['status']}`. The final current trace "
            f"arrived {stream['final_ms']:.2f} ms after the last assignment.", "",
        ])


    lines.extend(["## Analysis submissions", "",
                  "Instrumented gestures include jobs submitted before release even when never drawn. "
                  "Refresh counts starts at the end of editor observation. Queue time runs from request to task "
                  "start. Age runs from the producing edit to submission. Overtaken counts submissions "
                  "with a newer accepted edit already present. Next draw counts jobs shown at the first "
                  "overlay before release with unchanged demand and no intervening accepted edit. "
                  "Job p50 measures submission to completion for those eligible jobs, including misses. "
                  "Warp lists job counts × rasters per job. "
                  "Worker busy is the share of the drag window spent executing analysis, clipped at both ends.", ""])
    rows = []
    for scene, name, control in _controls(results):
        d = control["dispatch"]
        rows.append((scene, name, f"{d['immediate']}/{d['submitted']}", _value(d, "queue_ms"),
                     _value(d, "queue_ms", "p95"), _value(d, "edit_age_ms"),
                     f"{d['overtaken']}/{d['matched']}", f"{d['next_draw']}/{d['eligible']}",
                     _value(d, "eligible_ms", "p50"), _number(d["worker_percent"]),
                     ", ".join(f"{count} × {n}" for n, count in sorted(d["warp_rasters"].items())) or "–"))
    _table(lines, ("Scene", "Control", "Refresh starts", "Mean queue", "Queue p95", "Mean age",
                   "Overtaken", "Next draw", "Job p50", "Worker busy %", "Warp"), rows)
    lines.extend(["## Native drag latency", "",
                  "Means follow each producing edit to its first overlay draw during a gesture. "
                  "Screen latency covers only unambiguous X11 matches. Early counts results drawn "
                  "directly from a finished worker. For those paths, early wait ends at overlay entry "
                  "and the last two intervals start at overlay completion. Later collection and "
                  "publication add no time to first delivery. Redraw wait applies only to results "
                  "first shown after publication.", ""])
    rows = []
    for scenario, name, plot, data in _plots(results):
        pipe = data["pipeline"]
        phase = pipe["phases_ms"]
        rows.append((scenario, name, plot, _value(pipe, "edit_to_draw_ms"),
                     _value(pipe, "edit_to_screen_ms"), f"{pipe['previews']}/{pipe['count']}",
                     _value(phase, "before_route"),
                     _value(phase, "request_work"), _value(phase, "queued"), _value(phase, "worker"),
                     _value(phase, "redraw_wait"), _value(phase, "preview_wait"),
                     _value(pipe, "preview_to_poll_ms"), _value(pipe, "preview_to_publication_ms")))
    _table(lines, ("Scene", "Control", "Plot", "Edit → draw", "Edit → sample", "Early", "Pre-route",
                   "Request", "Queued", "Worker", "Redraw wait", "Early wait", "Early → poll",
                   "Early → publication"), rows)
    lines.extend(["## Where the worker-to-poll interval went", "",
                  "Mean milliseconds inside the poll wait for results with an observed ready poll. "
                  "This interval can include the early draw. Deferred counts paths that passed over "
                  "a scheduler turn. Paired counts results polled in the same turn as a viewport "
                  "preview or Output retry. The JSON separates the two. "
                  "The unobserved remainder includes time outside the measured Python callbacks "
                  "and draw markers. It cannot be assigned to a particular Blender subsystem. "
                  "Only one row per gesture is needed because the Tone plots share one job.", ""])
    workloads = [(s, n, next(iter(c["plots"].values()))["pipeline"])
                 for s, n, c in _controls(results)]
    workloads.extend((s, label, item["pipeline"]) for s, cases_for_scene in cases
                     for label, item in cases_for_scene.items())
    columns = ("turns", "timer_edges", "refresh", "events", "depsgraph", "viewport", "editor",
               "other_editor", "unobserved")
    _table(lines, ("Scene", "Control", "Poll wait", "First turn", "Extra turns", "Deferred",
                   "Paired", "Scheduler", "Timer edges", "Refresh", "Pointer",
                   "Depsgraph", "3D view", "Node editor", "Other editor", "Unobserved"),
           ((s, n, _value(pipe, "worker_to_poll_ms"), _value(pipe["poll"]["ms"], "until_turn"),
             _value(pipe["poll"]["ms"], "deferred"),
             f"{pipe['poll']['deferred_count']}/{pipe['poll']['count']}",
             f"{pipe['poll']['paired_count']}/{pipe['poll']['count']}",
             *(_value(pipe["poll_host_ms"], k) for k in columns)) for s, n, pipe in workloads))
    lines.extend(["## Scheduler and drawing", "",
                  "Mean measured durations. Requested intervals come from the timer return values. "
                  "Actual intervals are between callback entries. Region spans run from PRE_VIEW "
                  "to POST_PIXEL when both fired. These spans can overlap other work. A missing "
                  "span gives no timing information.", ""])
    workloads = [(s, name, c["spans_ms"]) for s, name, c in _controls(results)]
    workloads.extend((s, label, item["spans_ms"]) for s, cases_for_scene in cases
                     for label, item in cases_for_scene.items())
    columns = ("turns_requested", "turns_interval", "turns_wall", "refresh_interval",
               "refresh_wall", "task_retirement", "task_preview", "task_output_retry", "task_plot", "plot_check", "depsgraph",
               "viewport", "editor", "other_editor", "draws_wall", "upload_trace", "texture")
    _table(lines, ("Scene", "Control", "Requested", "Actual", "advance", "Refresh interval",
                   "Refresh", "Retirement", "Preview", "Retry", "Plot", "Plot check", "Depsgraph", "3D view",
                   "Node editor", "Other editor", "Overlay", "Trace", "Texture"),
           ((s, n, *(_value(spans, k) for k in columns)) for s, n, spans in workloads))
    lines.extend(["## Viewport and publication", "",
                  "First and repeat are the instrumented drags in order. The gap runs from a "
                  "dependency graph update to PRE_VIEW with no intervening edit or graph update. "
                  "View and Pixels split the 3D view at POST_VIEW. These are nested wall times. "
                  "Compilation counts positive samples at viewport markers. Blocks count positive "
                  "checks by the publication gate. Either can miss activity between samples. "
                  "The last columns count calls during motion.", ""])
    rows = []
    for scenario, name, control in _controls(results):
        for i, metrics in enumerate(control["redraw"]):
            spans = metrics["spans_ms"]
            rows.append((scenario, name, "repeat" if i else "first",
                         *(_value(spans, k, "p50") for k in ("graph_to_view", "view", "pixels", "viewport")),
                         _value(spans, "viewport", "maximum"),
                         f"{metrics['compilation_active']}/{metrics['compilation_samples']}",
                         sum(metrics["gate_blocks"].values()), metrics["invalidations"],
                         metrics["bake_mode_changes"],
                         *(metrics["calls"].get(k, 0) for k in (
                             "_schedule_preparation", "_publish_grade_parameters", "_write_output_sockets",
                             "redraw_headers", "redraw_all"))))
    _table(lines, ("Scene", "Control", "Trial", "Gap p50", "View p50", "Pixels p50", "3D p50", "3D max",
                   "Compilation", "Blocks", "Invalidations", "Bake changes",
                   "Prepare", "Publish", "Sockets", "Headers", "Full redraw"), rows)
    lines.extend(["## Numerical work", "",
                  "Mean cached worker times. Transform includes RGB conversion and Grade evaluation. "
                  "Individual functions nest inside the worker stages. The histogram includes feature "
                  "extraction shared with Appearance. Function times sum repeated calls in each "
                  "worker that used them. Additional per-call timings are in the JSON.", ""])
    columns = ("cached_density", "grade_prepare", "grade_transform", "_encode", "apply_warp",
               "apply", "_mapped_chart", "output_rgb", "_decode", "appearance_from_rgb",
               "tone_histogram", "appearance_distribution",
               "result_vectorscope", "warp_density", "output_chromaticity")
    _table(lines, ("Scene", "Control", "Total", "Prepare", "Transform", "Encode", "Warp", "Tone",
                   "Chart Output", "RGB Output", "Decode", "Appearance from RGB", "Histogram", "Distribution",
                   "Scope", "Warp bins", "Output"),
           ((s, n, *(_value(spans, k) for k in columns)) for s, n, spans in workloads))
    columns = ("_plot_samples", "select", "saturation_coordinates", "bin_colors", "_splat_components",
               "trace_rgba", "features", "_trace")
    _table(lines, ("Scene", "Control", "Linear projection", "White target", "Warp projection",
                   "Color bins", "Gaussian", "RGBA", "Shared features", "Appearance raster"),
           ((s, n, *(_value(spans, k) for k in columns)) for s, n, spans in workloads))
    lines.extend(["## Source control", "",
                  "The harness checks the warmed capture and the authored final settings in each "
                  "trial. Compare like source hashes across scenarios. Differences across hashes "
                  "include input variation.", ""])
    _table(lines, ("Scene", "CPU", "Height × width", "Capture digest"),
           ((s["session"], s["cpu"], ", ".join(f"{h} × {w}" for h, w in results[s["session"]]["dimensions"]),
             ", ".join(results[s["session"]]["source_hashes"])) for s in sessions))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("files", nargs=4, type=Path)
    args = parser.parse_args()
    sessions = [json.loads(path.read_text(encoding="utf8")) for path in args.files]
    results = summarize(sessions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.md").write_text(markdown(sessions, results), encoding="utf8")
    report = dict(schema=1, completed=True, summary=results, sessions=sessions)
    (args.output_dir / "report.json").write_text(json.dumps(report, allow_nan=False)+"\n",
                                                 encoding="utf8")


if __name__ == "__main__":
    main()
