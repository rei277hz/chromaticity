"""Correlate white-point publications with actual Shading preview pixels."""

from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median


_RGB_TOLERANCE = 2
_POINT_COUNT = 9
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MS = 1_000_000


def session_plan(drag_sessions, diagnostic_sessions):
    """Keep native input separate from the matched Gizmo cost measurement."""
    for trial in range(1, drag_sessions + 1):
        yield "drag", trial
    for trial in range(1, diagnostic_sessions + 1):
        yield "trace", trial
    for trial in range(1, diagnostic_sessions + 1):
        order = ("replay_scope", "replay") if trial % 2 else ("replay", "replay_scope")
        for mode in order:
            yield mode, trial


def _statistics(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "count": len(ordered),
        "p50": median(ordered),
        "p95": ordered[ceil(.95 * len(ordered)) - 1],
        "max": ordered[-1],
    }


def _palette(values):
    if (not isinstance(values, (list, tuple)) or len(values) != _POINT_COUNT
            or any(not isinstance(color, (list, tuple)) or len(color) != 3
                   or any(type(channel) is not int or not 0 <= channel <= 255
                          for channel in color)
                   for color in values)):
        raise ValueError("Expected nine sampled 8-bit RGB colors")
    return tuple(channel for color in values for channel in color)


def _distance(actual, expected):
    differences = [abs(left - right) for left, right in zip(actual, expected)]
    if max(differences) > _RGB_TOLERANCE:
        return None
    return sum(difference * difference for difference in differences)


def _matches(actual, choices, palettes):
    matches = []
    for signature in choices:
        expected = palettes.get(signature)
        if expected is not None:
            distance = _distance(actual, expected)
            if distance is not None:
                matches.append((distance, signature))
    matches.sort()
    if not matches or (len(matches) > 1 and matches[0][0] == matches[1][0]):
        return None, bool(matches)
    return matches[0][1], False


def _events(events, label):
    times = [event["time_ns"] for event in events]
    if (any(type(stamp) is not int or stamp < 0 for stamp in times)
            or any(earlier > later for earlier, later in pairwise(times))):
        raise ValueError(f"{label} timestamps are out of order")
    return times


def _capture_metrics(drag, captures):
    start, end = drag["started_ns"], drag["ended_ns"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("Invalid white drag measurement window")
    release = drag.get("release_ns", end)
    if type(release) is not int or release < end:
        raise ValueError("The white drag was released before the measurement ended")
    initial, final = drag["initial_signature"], drag["final_signature"]
    publications = drag["published"]
    publication_times = _events(publications, "Publication")
    palettes = {signature: _palette(rgb) for signature, rgb in drag["palettes"].items()}
    if initial not in palettes or final not in palettes:
        raise ValueError("Initial and final calibration palettes are required")

    latest = -1
    shown = initial
    shown_pixels = palettes[initial]
    initial_seen = False
    final_seen = None
    prior_end = 0
    intervals = []
    deliveries = []
    ambiguous = unmatched = 0

    for capture in captures:
        if capture.get("request_id") != drag["request_id"]:
            continue
        first, last = capture["start_ns"], capture["end_ns"]
        if (type(first) is not int or type(last) is not int
                or not prior_end <= first <= last):
            raise ValueError("White drag capture intervals overlap or are out of order")
        prior_end = last
        observed = _palette(capture["observed"])
        if last <= start:
            if _distance(observed, palettes[initial]) is not None:
                initial_seen = True
                shown_pixels = observed
            continue

        # A capture that straddles publication cannot establish when its pixels
        # were produced. Match only publications available before capture starts.
        eligible = bisect_right(publication_times, first)
        if first >= start and last <= end:
            intervals.append((first, last))
        if first < start or (first < end < last):
            continue
        choices = {shown: latest}
        for index in range(latest + 1, eligible):
            signature = publications[index]["signature"]
            choices.setdefault(signature, index)
        match, tied = _matches(observed, choices, palettes)

        if first >= release and eligible and publications[eligible - 1]["signature"] == final:
            # The released result can be witnessed again after the drag stops.
            # It must still be the newest published Grade at capture time.
            if match == final:
                final_seen = last
                break
        if last > end:
            continue
        if match is None:
            ambiguous += int(tied)
            unmatched += int(not tied)
        elif match == shown:
            shown_pixels = observed
        elif observed != shown_pixels:
            latest = choices[match]
            shown = match
            shown_pixels = observed
            deliveries.append({
                "signature": match,
                "published_ns": publication_times[latest],
                "capture_start_ns": first,
                "capture_end_ns": last,
                "observed": capture["observed"],
            })

    quality = []
    if not initial_seen:
        quality.append("Initial Grade pixels were not observed before the drag")
    if not intervals:
        quality.append("The capture has no observations during the drag")
    if final_seen is None:
        quality.append("The released Grade has no matching preview capture")
    if initial == final or palettes[initial] == palettes[final]:
        quality.append("Initial and final preview witnesses are indistinguishable")
    return deliveries, intervals, final_seen, ambiguous, unmatched, quality


def _stage_metrics(spans, start, end):
    timings = defaultdict(list)
    helpers = defaultdict(lambda: defaultdict(int))
    for span in spans:
        first, last = span["start_ns"], span["end_ns"]
        if not first <= last:
            raise ValueError("A timing probe ended before it started")
        if not start <= first < end:
            continue
        stage = span["stage"]
        role = span.get("role")
        key = f"{stage}/{role}" if role else stage
        timings[key].append(span.get("exclusive_ns", last - first) / _NS_PER_MS)
        if role and (size := span.get("bytes")) is not None:
            helpers[role][stage] += size
    return ({stage: _statistics(values) for stage, values in sorted(timings.items())},
            {role: dict(stages) for role, stages in sorted(helpers.items())})


def _trajectory(drag):
    """Repeat measured acceptances at their original offsets, then apply the release value."""
    start, end = drag["started_ns"], drag["ended_ns"]
    accepted = drag["accepted"]
    if (not accepted or accepted[-1]["signature"] != drag["final_signature"]
            or not end <= accepted[-1]["time_ns"] <= drag["release_ns"]):
        raise ValueError("Trace has no accepted final source white at release")
    measured = [event for event in accepted if start <= event["time_ns"] < end]
    if not measured:
        raise ValueError("Trace has no accepted source white during the drag")
    trajectory = []
    for event in [*measured, accepted[-1]]:
        xy = event["xy"]
        if len(xy) != 2 or not all(map(isfinite, xy)):
            raise ValueError("Trace contains an invalid source white")
        trajectory.append({"offset_ns": min(event["time_ns"], end) - start, "xy": xy})
    return trajectory


def summarize_session(session, *, trajectory=None):
    """Retain failed sessions as diagnostics and exclude them from measurements."""
    mode = session["mode"]
    row = {"mode": mode, "trial": session["trial"]}
    try:
        if not session["completed"]:
            raise ValueError(session.get("error") or "Blender session did not finish")
        drag = session["white_drag"]
        row.update(_metrics(session))
        if mode == "trace" and row["valid"]:
            row["trajectory"] = _trajectory(drag)
        if mode in ("replay", "replay_scope"):
            requested = [{"offset_ns": event["requested_ns"] - drag["started_ns"], "xy": event["xy"]}
                         for event in drag["input_events"]]
            if not trajectory or requested != trajectory:
                raise ValueError("Replay missed or changed the scheduled source-white edits")
            if [event["xy"] for event in drag["accepted"]] != [event["xy"] for event in trajectory]:
                raise ValueError("Replay did not accept the traced source whites")
            if drag["scope_open"] != (mode == "replay_scope"):
                raise ValueError("Replay used the wrong Gizmo visibility")
    except (KeyError, TypeError, ValueError) as error:
        row.setdefault("quality", []).append(str(error))
        row["valid"] = False
    return row


def _metrics(session):
    """Measure distinct verified preview updates within the drag window."""
    drag = session["white_drag"]
    start, end = drag["started_ns"], drag["ended_ns"]
    deliveries, intervals, final_seen, ambiguous, unmatched, quality = _capture_metrics(
        drag, session["captures"],
    )
    accepted = drag["accepted"]
    accepted_times = _events(accepted, "Accepted input")
    published = drag["published"]
    measured_accepted = [entry for entry in accepted if start <= entry["time_ns"] < end]
    accepted_by_signature = defaultdict(list)
    for entry, when in zip(accepted, accepted_times):
        accepted_by_signature[entry["signature"]].append(when)
    measured_publications = [entry for entry in published if start <= entry["time_ns"] < end]
    spans = drag.get("spans", session.get("spans", []))
    stages, helper_bytes = _stage_metrics(spans, start, end)
    duration = (end - start) / _NS_PER_SECOND
    captured = [entry["capture_end_ns"] for entry in deliveries]
    seen_publications = {(entry["signature"], entry["published_ns"]) for entry in deliveries}

    def accepted_before(signature, publication):
        timestamps = accepted_by_signature[signature]
        index = bisect_right(timestamps, publication) - 1
        return timestamps[index] if index >= 0 else None

    def accepted_latency(signature, publication, observed):
        accepted_at = accepted_before(signature, publication)
        return (observed - accepted_at) / _NS_PER_MS if accepted_at is not None else None

    delivered_settings = {(entry["signature"], accepted_before(entry["signature"], entry["time_ns"]))
                          for entry in published}
    last_acceptance = accepted_times[-1] if accepted_times else None
    superseded = sum(
        (entry["signature"], entry["time_ns"]) not in delivered_settings
        and entry["time_ns"] < last_acceptance
        for entry in measured_accepted
    )
    before_worker = []
    after_worker = []
    workers = defaultdict(list)
    for span in spans:
        if span["stage"] == "worker_execute" and span.get("preparation_signature"):
            workers[span["preparation_signature"]].append(span)
    for entry in measured_publications:
        accepted_at = accepted_before(entry["signature"], entry["time_ns"])
        if accepted_at is None:
            continue
        candidates = [span for span in workers[entry.get("preparation_signature", "")]
                      if accepted_at <= span["start_ns"] <= span["end_ns"] <= entry["time_ns"]]
        if candidates:
            worker = max(candidates, key=lambda span: span["end_ns"])
            before_worker.append((worker["start_ns"] - accepted_at) / _NS_PER_MS)
            after_worker.append((entry["time_ns"] - worker["end_ns"]) / _NS_PER_MS)

    return {
        "environment": session.get("environment"),
        "viewport_region": drag.get("viewport_region"),
        "capture_points": drag.get("capture_points"),
        "viewport_shading": drag.get("viewport_shading"),
        "duration_seconds": duration,
        "valid": not quality,
        "quality": quality,
        "input_events": len(drag["input_events"]),
        "accepted_settings": len(measured_accepted),
        "unique_accepted_settings": len({entry["signature"] for entry in measured_accepted}),
        "publications": len(measured_publications),
        "superseded_before_publication": superseded,
        "published_but_unseen": sum(
            (entry["signature"], entry["time_ns"]) not in seen_publications
            for entry in measured_publications
        ),
        "preview_updates": len(deliveries),
        "fps": len(deliveries) / duration,
        "interval_fps": (None if len(captured) < 2 or captured[-1] == captured[0]
                         else (len(captured) - 1) * _NS_PER_SECOND / (captured[-1] - captured[0])),
        "preview_gap_ms": _statistics((right - left) / _NS_PER_MS
                                      for left, right in pairwise(captured)),
        "accepted_to_publication_ms": _statistics(
            latency for entry in measured_publications
            if (latency := accepted_latency(entry["signature"], entry["time_ns"],
                                            entry["time_ns"])) is not None
        ),
        "accepted_to_preview_ms": _statistics(
            latency for entry in deliveries
            if (latency := accepted_latency(entry["signature"], entry["published_ns"],
                                            entry["capture_end_ns"])) is not None
        ),
        "publication_to_preview_ms": _statistics(
            (entry["capture_end_ns"] - entry["published_ns"]) / _NS_PER_MS
            for entry in deliveries
        ),
        "accepted_to_worker_start_ms": _statistics(before_worker),
        "worker_end_to_publication_ms": _statistics(after_worker),
        "release_to_final_preview_ms": (None if final_seen is None
                                        else (final_seen - drag.get("release_ns", end)) / _NS_PER_MS),
        "capture_gap_ms": _statistics((right[1] - left[1]) / _NS_PER_MS
                                      for left, right in pairwise(intervals)),
        "capture_duration_ms": _statistics((last - first) / _NS_PER_MS
                                           for first, last in intervals),
        "capture_count": len(intervals),
        "ambiguous_captures": ambiguous,
        "unmatched_captures": unmatched,
        "stages_ms": stages,
        "helper_bytes_by_stage": helper_bytes,
        "deliveries": deliveries,
    }


def _pair_summaries(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row["mode"] in ("replay_scope", "replay"):
            pairs[row["trial"]][row["mode"]] = row
    comparisons = []
    for trial, pair in sorted(pairs.items()):
        off, on = pair.get("replay"), pair.get("replay_scope")
        quality = []
        if not all(row and row["valid"] for row in (off, on)):
            quality.append("Both replays must complete with valid pixel evidence")
        elif any(off[key] != on[key] for key in (
                "environment", "viewport_region", "capture_points", "viewport_shading",
                "duration_seconds")):
            quality.append("Replay hardware, viewport or duration differs")
        comparison = {"trial": trial, "valid": not quality, "quality": quality,
                      "delta_fps": None, "delta_interval_fps": None, "delta_settle_ms": None}
        if not quality:
            comparison["delta_fps"] = on["fps"] - off["fps"]
            if on["interval_fps"] is not None and off["interval_fps"] is not None:
                comparison["delta_interval_fps"] = on["interval_fps"] - off["interval_fps"]
            comparison["delta_settle_ms"] = (on["release_to_final_preview_ms"]
                                             - off["release_to_final_preview_ms"])
        comparisons.append(comparison)
    return comparisons


def _ranges(rows, fields):
    summary = {"count": len(rows)}
    for field in fields:
        values = [row[field] for row in rows if row[field] is not None]
        if values:
            summary[field] = {"count": len(values), "p50": median(values),
                              "min": min(values), "max": max(values)}
    return summary


def _number(value, *, signed=False):
    if value is None:
        return "—"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _median_range(summary):
    if summary is None:
        return "—"
    return f"{summary['p50']:.2f} ({summary['min']:.2f}–{summary['max']:.2f})"


def _markdown(report):
    summary = report["summary"]
    rows = summary["sessions"]
    extension = report["extension"]
    status = "Complete" if report["completed"] else "Incomplete"
    width, height = report["source"]["dimensions"]
    lines = [
        "# Shading white-point preview timing", "",
        f"**{status}** · Run `{report['run_id']}` · Profile `{report['profile']}`", "",
        f"Revision `{extension['revision']}` · Extension SHA-256 `{extension['sha256']}`", "",
        f"Source image {width}×{height} Linear Rec.2020 EXR.", "",
    ]
    if environment := next((row["environment"] for row in rows if row.get("environment")), None):
        lines += [
            f"Blender {environment['blender_version']} ({environment['blender_build']}) "
            f"with {environment['gpu']['renderer']} ({environment['gpu']['backend']}).", "",
        ]
    lines += [
        "Drag uses native pointer events. Trace repeats the drag with detailed probes.",
        "Replay applies the same traced edits with the Gizmo open (replay_scope) or closed (replay).",
        "Preview FPS uses the intervals between confirmed previews. Delivery FPS divides",
        "confirmed updates by the full drag window. Sampling nine X11 colors gives a lower",
        "bound on visible updates. Settling includes sampling and readback delay.", "",
        "## Medians and ranges", "",
        "| Mode | Valid sessions | Preview FPS | Delivery FPS | Release to final pixels (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, metrics in summary["modes"].items():
        values = [_median_range(metrics.get(metric)) for metric in (
            "interval_fps", "fps", "release_to_final_preview_ms",
        )]
        lines.append(f"| {mode} | {metrics['count']} | " + " | ".join(values) + " |")
    lines += ["", "## Gizmo overhead", "",
              "Differences are Gizmo open minus closed for matched replay pairs.", "",
              "| Pair | Preview FPS difference | Delivery FPS difference | Settling difference (ms) |",
              "|---|---:|---:|---:|"]
    deltas = ("delta_interval_fps", "delta_fps", "delta_settle_ms")
    for pair in summary["comparisons"]:
        values = [_number(pair[key], signed=True) for key in deltas]
        lines.append(f"| {pair['trial']} | " + " | ".join(values) + " |")
    values = [_median_range(summary["replay_deltas"].get(key)) for key in deltas]
    lines.append("| Median (range) | " + " | ".join(values) + " |")
    lines += ["", "## Sessions", "",
              "| Mode | Trial | Preview FPS | Delivery FPS | Preview gap p50 / p95 ms | Accepted | Superseded | Published | Visible | Capture gap p95 ms | Settling ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        prefix = f"| {row['mode']} | {row['trial']} |"
        if not row["valid"]:
            lines.append(prefix + " — |" * 9)
            continue
        gap = row["preview_gap_ms"]
        gaps = f"{gap['p50']:.1f} / {gap['p95']:.1f}" if gap else "—"
        capture = row["capture_gap_ms"]
        lines.append(f"{prefix} {_number(row['interval_fps'])} | {_number(row['fps'])} | "
                     f"{gaps} | {row['accepted_settings']} | {row['superseded_before_publication']} | "
                     f"{row['publications']} | {row['preview_updates']} | "
                     f"{_number(capture and capture['p95'])} | {_number(row['release_to_final_preview_ms'])} |")

    if report["errors"]:
        lines += ["", "## Incomplete evidence", "", *(f"- {issue}" for issue in report["errors"])]

    lines += ["", "## Timing breakdown", "",
              "| Mode | Trial | Stage | Samples | p50 ms | p95 ms |",
              "|---|---:|---|---:|---:|---:|"]
    for row in rows:
        if not row["valid"]:
            continue
        metrics = {
            "Accepted to publication": row["accepted_to_publication_ms"],
            "Accepted to preview": row["accepted_to_preview_ms"],
            "Publication to preview": row["publication_to_preview_ms"],
            "Accepted to worker start": row["accepted_to_worker_start_ms"],
            "Worker end to publication": row["worker_end_to_publication_ms"],
            **row["stages_ms"],
        }
        for stage, timing in metrics.items():
            if timing is not None:
                lines.append(f"| {row['mode']} | {row['trial']} | {stage} | "
                             f"{timing['count']} | {timing['p50']:.1f} | {timing['p95']:.1f} |")
    lines += ["", "Individual input, publication, and pixel observations are in `report.json`.",
              "The JSON also records bytes inspected or written by each helper-image probe.", ""]
    return "\n".join(lines)


def write_report(report, rows, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    comparisons = _pair_summaries(rows)
    valid_pairs = [pair for pair in comparisons if pair["valid"]]
    paired_trials = {pair["trial"] for pair in valid_pairs}
    modes = {}
    for mode in ("drag", "trace", "replay_scope", "replay"):
        samples = [row for row in rows if row["mode"] == mode and row["valid"]
                   and (mode in ("drag", "trace") or row["trial"] in paired_trials)]
        modes[mode] = _ranges(samples, ("fps", "interval_fps", "release_to_final_preview_ms"))
    report["summary"] = {
        "sessions": rows, "comparisons": comparisons, "modes": modes,
        "replay_deltas": _ranges(valid_pairs, ("delta_fps", "delta_interval_fps", "delta_settle_ms")),
    }
    workload = report["workload"]
    expected = list(session_plan(workload["drag_sessions"], workload["trace_sessions"]))
    if [(row["mode"], row["trial"]) for row in rows] != expected:
        report["errors"].append("The session sequence is incomplete.")
    report["errors"].extend(
        f"{row.get('mode', 'Replay pair')} {row['trial']} — {issue}"
        for row in [*rows, *comparisons] for issue in row["quality"]
    )
    report["completed"] = not report["errors"]
    (output / "report.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8",
    )
    (output / "report.md").write_text(_markdown(report), encoding="utf-8")
