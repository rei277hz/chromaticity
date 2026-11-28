"""Formatting and summary helpers for Appearance Distribution timings."""

from math import ceil, isfinite
from pathlib import Path
import json


MEASUREMENTS = (
    "preview_evaluation_seconds",
    "preview_analysis_seconds",
    "preview_calculation_seconds",
    "exact_analysis_seconds",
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
            or iterations < 1 or warmup < 2
            or not isfinite(timeout) or timeout <= 0.):
        raise ValueError("Iterations must be positive, warmup at least two, and timeout positive")


def summarize_workloads(workloads):
    result = {}
    for workload in workloads:
        for measurement in MEASUREMENTS:
            result[f"{workload['name']}:{measurement}"] = summary(
                sample[measurement]
                for sample in workload.get("samples", ())
                if sample.get(measurement) is not None
            )
    return result


def write_report(output_dir, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report["summary"] = summarize_workloads(report.get("workloads", ()))
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )

    profile = report.get("profile", {})
    environment = report.get("environment", {})
    lines = [
        "# Appearance Distribution calculation timing",
        "",
        "The benchmark runs the warmed preview evaluator and appearance analysis directly. "
        "It excludes task scheduling, source capture/render, policy checks, publication, "
        "and UI drawing. Preview evaluation includes parameter/input binding and synchronous "
        "GPU readback. Both workloads use deterministic synthetic fixtures. Preview starts "
        "from generated linear RGBA; exact analysis uses generated final appearance-domain samples.",
        "",
        f"Blender `{report.get('blender', 'unknown')}`; GPU backend "
        f"`{report.get('gpu', {}).get('backend', 'unknown')}`; renderer "
        f"`{report.get('gpu', {}).get('renderer', 'unknown')}`.",
        f"CPU `{environment.get('cpu_model') or 'unknown'}` with "
        f"{environment.get('logical_cpus', 'unknown')} logical CPUs; "
        f"platform `{environment.get('platform', 'unknown')}`.",
        f"{profile.get('warmup_runs', 0)} warm-up runs and "
        f"{profile.get('measured_runs', 0)} measured runs per workload.",
        "",
        "| Workload | Input size | Preview samples | Calculation | Samples | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for workload in report.get("workloads", ()):
        width, height = workload["dimensions"]
        for measurement in MEASUREMENTS:
            value = report["summary"].get(f"{workload['name']}:{measurement}")
            if value is None:
                continue
            label = measurement.removesuffix("_seconds").replace("_", " ")
            lines.append(
                f"| {workload['name']} | {width} x {height} | "
                f"{workload['preview_samples']} | {label} | {value['count']} | "
                f"{1000 * value['p50_seconds']:.3f} | "
                f"{1000 * value['p95_seconds']:.3f} | "
                f"{1000 * value['maximum_seconds']:.3f} |"
            )
    lines.extend((
        "",
        "Preview calculation is the per-run sum of direct Grade preview evaluation "
        "and preview appearance analysis. Exact analysis covers only the final plot "
        "calculation on deterministic synthetic appearance-domain pixels, not scene captures. "
        "No performance gate is applied.",
        "",
    ))
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf8")


__all__ = ("MEASUREMENTS", "summary", "summarize_workloads", "validate_profile", "write_report")
