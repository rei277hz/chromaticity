"""Correlate white-point publications with actual Shading preview pixels."""

from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise
import json
from math import ceil
from pathlib import Path
from statistics import median


_RGB_TOLERANCE = 2
_POINT_COUNT = 9
_NS_PER_SECOND = 1_000_000_000
_NS_PER_MS = 1_000_000
_VERSIONS = ("v56", "current")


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


def summarize_session(session):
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
        "version": session["version"],
        "pair": session["pair"],
        "mode": session["mode"],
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
        key = (row["mode"], row["pair"])
        if row["version"] not in _VERSIONS or row["version"] in pairs[key]:
            raise ValueError(f"Unexpected or duplicate white drag session {key}, {row['version']}")
        pairs[key][row["version"]] = row

    comparisons = []
    for (mode, pair), pair_rows in sorted(pairs.items()):
        baseline, current = (pair_rows.get(version) for version in _VERSIONS)
        valid = all(row is not None and row["valid"] for row in (baseline, current))
        quality = []
        if valid and any(baseline[field] != current[field] for field in (
                "environment", "viewport_region", "capture_points", "viewport_shading",
                "duration_seconds")):
            quality.append("The two sessions differ in hardware, viewport, or drag duration.")
            valid = False
        comparison = {"mode": mode, "pair": pair, "valid": valid, "delta_fps": None,
                      "delta_percent": None, "delta_interval_fps": None, "quality": quality}
        if valid:
            baseline_fps, current_fps = baseline["fps"], current["fps"]
            comparison["delta_fps"] = current_fps - baseline_fps
            if baseline_fps:
                comparison["delta_percent"] = 100 * comparison["delta_fps"] / baseline_fps
            if baseline["interval_fps"] is not None and current["interval_fps"] is not None:
                comparison["delta_interval_fps"] = current["interval_fps"] - baseline["interval_fps"]
        comparisons.append(comparison)
    return comparisons


def _mode_summaries(rows, comparisons):
    valid_pairs = {(row["mode"], row["pair"]) for row in comparisons if row["valid"]}
    summaries = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        paired = [row for row in rows if row["mode"] == mode and (mode, row["pair"]) in valid_pairs]
        deltas = [row for row in comparisons if row["mode"] == mode and row["valid"]]
        samples = {
            f"{version}_{metric}": [row[metric] for row in paired
                                   if row["version"] == version and row[metric] is not None]
            for version in _VERSIONS for metric in ("fps", "interval_fps")
        }
        samples.update({
            metric: [row[metric] for row in deltas if row[metric] is not None]
            for metric in ("delta_fps", "delta_interval_fps")
        })
        summaries[mode] = {
            "pairs": len(deltas),
            **{metric: {"p50": median(values), "min": min(values), "max": max(values)}
               for metric, values in samples.items() if values},
        }
    return summaries


def _stat_text(summary, field="p95"):
    return "—" if summary is None else f"{summary[field]:.1f}"


def _median_range(summary):
    if summary is None:
        return "—"
    return f"{summary['p50']:.2f} ({summary['min']:.2f}–{summary['max']:.2f})"


def _markdown(report, rows, comparisons, modes):
    lines = [
        "# Shading white-point preview timing", "",
        f"Run `{report['run_id']}` used the `{report['profile']}` profile.", "",
        "Preview-to-preview FPS uses the intervals between confirmed Grade previews.",
        "Delivery FPS divides confirmed updates by the full drag window.",
        "Palette matching and X11 sampling give a lower bound on visible updates.",
        "Capture completion timestamps include sampling and readback delay.", "",
        "## Paired medians and ranges", "",
        "| Mode | Pairs | v56 preview FPS | Current preview FPS | Paired difference | v56 delivery FPS | Current delivery FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if geometry := report.get("source"):
        size = geometry.get("dimensions") or geometry.get("size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            lines[4:4] = [f"Source image {size[0]}×{size[1]} Linear Rec.2020 EXR.", ""]
    if environment := next((row["environment"] for row in rows if row.get("environment")), None):
        lines[4:4] = [
            f"Blender {environment['blender_version']} ({environment['blender_build']}) "
            f"with {environment['gpu']['renderer']} ({environment['gpu']['backend']}).", "",
        ]
    for mode, metrics in modes.items():
        values = [_median_range(metrics.get(metric)) for metric in (
            "v56_interval_fps", "current_interval_fps", "delta_interval_fps",
            "v56_fps", "current_fps",
        )]
        lines.append(f"| {mode} | {metrics['pairs']} | " + " | ".join(values) + " |")
    lines += ["", "## Sessions", "",
              "| Mode | Pair | Extension | Preview FPS | Delivery FPS | Preview gap p50 / p95 ms | Accepted | Superseded | Published | Visible | Capture gap p95 ms |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if "fps" not in row:
            lines.append(f"| {row['mode']} | {row['pair']} | {row['version']} | — | — | — | — | — | — | — | — |")
            continue
        fps = f"{row['fps']:.2f}" if row["valid"] else "—"
        interval_fps = row["interval_fps"]
        interval = f"{interval_fps:.2f}" if row["valid"] and interval_fps is not None else "—"
        gap = row["preview_gap_ms"]
        lines.append(f"| {row['mode']} | {row['pair']} | {row['version']} | {interval} | {fps} | "
                     f"{_stat_text(gap, 'p50')} / {_stat_text(gap)} | {row['accepted_settings']} | "
                     f"{row['superseded_before_publication']} | {row['publications']} | "
                     f"{row['preview_updates']} | "
                     f"{_stat_text(row['capture_gap_ms'])} |")
    lines += ["", "## Paired FPS difference", "",
              "| Mode | Pair | Current minus v56 preview FPS | Delivery FPS difference | Delivery FPS change |",
              "|---|---:|---:|---:|---:|"]
    for comparison in comparisons:
        delta = comparison["delta_fps"]
        percent = comparison["delta_percent"]
        delta_interval = comparison["delta_interval_fps"]
        delta_text = "—" if delta is None else f"{delta:+.2f}"
        interval_text = "—" if delta_interval is None else f"{delta_interval:+.2f}"
        percent_text = "—" if percent is None else f"{percent:+.1f}%"
        lines.append(f"| {comparison['mode']} | {comparison['pair']} | {interval_text} | "
                     f"{delta_text} | {percent_text} |")

    if quality := [(row, issue) for row in [*rows, *comparisons] for issue in row["quality"]]:
        lines += ["", "## Capture evidence", ""]
        for row, issue in quality:
            version = f", {row['version']}" if "version" in row else ""
            lines.append(f"- {row['mode']}, pair {row['pair']}{version}. {issue}")
    if errors := report.get("errors"):
        lines += ["", "## Run errors", "", *(f"- {error}" for error in errors)]

    lines += ["", "## Timing breakdown", "",
              "| Mode | Pair | Extension | Stage | Samples | p50 ms | p95 ms |",
              "|---|---:|---|---|---:|---:|---:|"]
    for row in rows:
        if "fps" not in row:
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
                lines.append(f"| {row['mode']} | {row['pair']} | {row['version']} | {stage} | "
                             f"{timing['count']} | {_stat_text(timing, 'p50')} | {_stat_text(timing)} |")
    lines += ["", "Individual input, publication, and pixel observations are in `report.json`.",
              "The JSON also records bytes inspected or written by each helper-image probe.", ""]
    return "\n".join(lines)


def write_report(report, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for session in report["sessions"]:
        try:
            if session.get("completed") is False:
                raise ValueError("Blender session did not finish")
            row = summarize_session(session)
        except (KeyError, TypeError, ValueError) as error:
            row = {**{key: session[key] for key in ("version", "pair", "mode")},
                   "valid": False, "quality": [str(error)]}
        rows.append(row)
    comparisons = _pair_summaries(rows)
    modes = _mode_summaries(rows, comparisons)
    summary = {"sessions": rows, "comparisons": comparisons, "modes": modes}
    (output / "report.json").write_text(
        json.dumps({**report, "summary": summary}, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (output / "report.md").write_text(_markdown(report, rows, comparisons, modes), encoding="utf-8")
    return summary
