"""Format end-to-end Appearance Distribution update timings."""

from math import ceil, isfinite
from pathlib import Path
import json


MEASUREMENTS = (
    "edit_to_appearance_publish_seconds",
    "edit_to_appearance_draw_seconds",
    "edit_to_analysis_request_seconds",
    "analysis_request_to_task_start_seconds",
    "task_start_to_appearance_publish_seconds",
)

BREAKDOWN_STAGES = (
    "route_signature",
    "grade_prepare",
    "grade_transform",
    "tone_histogram",
    "appearance_distribution",
    "cached_density",
    "snapshot",
    "helper_probe_wait",
    "capture_setup",
    "capture_render",
    "capture_readback",
    "result_vectorscope",
    "publish",
)


def summary(values):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    if not all(isfinite(value) and value >= 0. for value in values):
        raise ValueError("Timing samples must be finite and nonnegative")
    return {
        "count": len(values),
        "p50_seconds": values[max(0, ceil(len(values) * .50) - 1)],
        "p95_seconds": values[max(0, ceil(len(values) * .95) - 1)],
        "maximum_seconds": values[-1],
    }


def validate_profile(iterations, warmup, timeout):
    if (type(iterations) is not int or type(warmup) is not int
            or iterations < 1 or warmup < 1
            or not isfinite(timeout) or timeout <= 0.):
        raise ValueError("Iterations and warm-up must be positive, and timeout must be positive")


def summarize_scenarios(scenarios):
    result = {}
    for scenario in scenarios:
        for measurement in MEASUREMENTS:
            result[f"{scenario['name']}:{measurement}"] = summary(
                sample[measurement]
                for sample in scenario.get("samples", ())
                if sample.get(measurement) is not None
            )
    return result


def summarize_breakdown(scenarios):
    result = {}
    for scenario in scenarios:
        for stage in BREAKDOWN_STAGES:
            values = []
            for sample in scenario.get("samples", ()):
                duration = sum(
                    item["duration_seconds"]
                    for item in sample.get("runtime_timings", ())
                    if item["stage"] == stage
                )
                if duration:
                    values.append(duration)
            result[f"{scenario['name']}:{stage}"] = summary(values)
    return result


def validate_scenarios(scenarios, expected_samples):
    if len(scenarios) != 2:
        raise ValueError("The report requires Grade-only and dependent-Stack scenarios")
    names = {scenario.get("name") for scenario in scenarios}
    if names != {"grade_only", "grade_with_dependent_stack"}:
        raise ValueError("The report scenarios are incomplete")
    for scenario in scenarios:
        samples = scenario.get("samples", ())
        if len(samples) != expected_samples:
            raise ValueError(
                f"{scenario['name']} has {len(samples)} samples, expected {expected_samples}"
            )
        source_capture = scenario.get("source_capture")
        if not isinstance(source_capture, dict):
            raise ValueError(f"{scenario['name']} is missing initial input-capture timings")
        source_duration = source_capture.get("task_to_current_publish_seconds")
        if (not isinstance(source_duration, (int, float)) or not isfinite(source_duration)
                or source_duration < 0.):
            raise ValueError(f"{scenario['name']} has invalid input-capture timing")
        for sample in samples:
            if sample.get("appearance_capture_jobs", 0) != 0:
                raise ValueError("Grade edits must not start appearance capture jobs")
            if sample.get("appearance_capture_tasks", 0) != 0:
                raise ValueError("Grade edits must not start appearance capture tasks")
            if sample.get("source_recapture_tasks_after_edit", 0) != 0:
                raise ValueError("Grade edits must not recapture source pixels")
            if sample.get("source_capture_jobs_after_edit", 0) != 0:
                raise ValueError("Grade edits must not launch source capture workers")
            for measurement in MEASUREMENTS:
                value = sample.get(measurement)
                if value is None and measurement in {
                        "analysis_request_to_task_start_seconds",
                        "task_start_to_appearance_publish_seconds"}:
                    continue
                if (not isinstance(value, (int, float)) or not isfinite(value)
                        or value < 0.):
                    raise ValueError(f"Sample is missing a valid {measurement}")


def write_report(output_dir, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_scenarios(report.get("scenarios", ()), report["profile"]["measured_runs"])
    report["summary"] = summarize_scenarios(report.get("scenarios", ()))
    report["breakdown_summary"] = summarize_breakdown(report.get("scenarios", ()))
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )

    profile = report.get("profile", {})
    lines = [
        "# Appearance Distribution end-to-end timing",
        "",
        "Each sample starts immediately before a Midtones EV value change and ends at "
        "the first completed draw of the current derived Appearance Distribution "
        "trace for that value. Synthetic property edits mark the Gizmo as actively "
        "dragging. It includes task scheduling, the Grade transform "
        "of cached source pixels, both plot analyses, publication, and diagram "
        "drawing. Grade edits must "
        "reuse the input scope capture and must not start an appearance capture. "
        "The runner changes the "
        "Midtones EV RNA property used by the Shading control without simulating mouse "
        "delivery. Its Linux display fixture uses Mesa llvmpipe.",
        "",
        f"Blender `{report.get('blender', 'unknown')}`; GPU backend "
        f"`{report.get('gpu', {}).get('backend', 'unknown')}`; renderer "
        f"`{report.get('gpu', {}).get('renderer', 'unknown')}`.",
        f"{profile.get('warmup_runs', 0)} warm-up edits and "
        f"{profile.get('measured_runs', 0)} measured edits per scenario.",
        "",
        "| Scenario | Measurement | Samples | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scenario in report.get("scenarios", ()):
        for measurement in MEASUREMENTS:
            value = report["summary"].get(f"{scenario['name']}:{measurement}")
            if value is None:
                continue
            label = measurement.removesuffix("_seconds").replace("_", " ")
            lines.append(
                f"| {scenario['name']} | {label} | {value['count']} | "
                f"{1000 * value['p50_seconds']:.3f} | "
                f"{1000 * value['p95_seconds']:.3f} | "
                f"{1000 * value['maximum_seconds']:.3f} |"
            )
    lines.extend((
        "",
        "| Scenario | Initial source measurement | Duration (ms) | Input capture jobs |",
        "|---|---|---:|---:|",
    ))
    for scenario in report.get("scenarios", ()):
        capture = scenario["source_capture"]
        lines.append(
            f"| {scenario['name']} | task to current input publication | "
            f"{1000 * capture['task_to_current_publish_seconds']:.3f} | "
            f"{capture['input_capture_jobs']} |"
        )
    lines.extend((
        "",
        "| Scenario | Component | Samples | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ))
    for scenario in report.get("scenarios", ()):
        for stage in BREAKDOWN_STAGES:
            value = report["breakdown_summary"].get(f"{scenario['name']}:{stage}")
            if value is None:
                continue
            lines.append(
                f"| {scenario['name']} | {stage.replace('_', ' ')} | {value['count']} | "
                f"{1000 * value['p50_seconds']:.3f} | "
                f"{1000 * value['p95_seconds']:.3f} | "
                f"{1000 * value['maximum_seconds']:.3f} |"
            )
    drag_scenarios = report.get("continuous_drag")
    if isinstance(drag_scenarios, dict):
        lines.extend((
            "",
            "## Continuous full-sample Tone drag",
            "",
            "The runner submits a stream of Midtones EV values against the same full captured pixel set. "
            "It records exact current publications and completed appearance draws, including the final value.",
            "",
            "| Scenario | Edits | Current publications | Draws | Superseded edits | Samples | First draw (ms) | Last edit to draw (ms) | Maximum draw gap (ms) | Recaptures |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ))
        for scenario, drag in drag_scenarios.items():
            if not isinstance(drag, dict):
                continue
            gap = drag.get("inter_draw_gap_seconds", {})
            lines.append(
                f"| {scenario} | {drag.get('requested_edits', 0)} | "
                f"{drag.get('current_publication_generations', 0)} | "
                f"{drag.get('current_draw_generations', 0)} | "
                f"{drag.get('superseded_edit_count', 0)} | "
                f"{drag.get('captured_samples_per_generation', 0)} | "
                f"{1000 * (drag.get('first_current_draw_seconds') or 0.):.3f} | "
                f"{1000 * drag.get('last_edit_to_current_draw_seconds', 0.):.3f} | "
                f"{1000 * gap.get('maximum', 0.):.3f} | "
                f"{drag.get('source_capture_job_count', 0) + drag.get('input_capture_tasks_without_cached_samples', 0)} |"
            )
    lines.extend((
        "",
        "Per-edit capture job starts and runtime timing spans are included in "
        "`report.json` to distinguish source capture, derived evaluation, analysis, "
        "and publication from end-to-end waiting. The benchmark does not enforce a "
        "performance threshold.",
        "",
    ))
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf8")


__all__ = (
    "BREAKDOWN_STAGES", "MEASUREMENTS", "summary", "summarize_breakdown",
    "summarize_scenarios", "validate_profile",
    "validate_scenarios", "write_report",
)
