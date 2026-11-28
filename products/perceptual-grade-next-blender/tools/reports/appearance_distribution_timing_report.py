"""Formatting and summary helpers for Appearance Distribution timings."""

from math import ceil, isfinite
from pathlib import Path
import json


MEASUREMENTS = (
    "stage2_transform_seconds",
    "tone_histogram_seconds",
    "appearance_distribution_seconds",
    "combined_calculation_seconds",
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
        raise ValueError("Iterations and warmup must be positive, and timeout positive")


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
        "The benchmark runs the cached-pixel Stage 1+2 transform and both plot analyses directly. "
        "It excludes task scheduling, source capture/render, policy checks, publication, "
        "and UI drawing. Both workloads use deterministic synthetic source RGBA fixtures, "
        "and all cached pixels are analyzed before Stage 3 Adaptance and Warp.",
        "",
        f"Blender `{report.get('blender', 'unknown')}`.",
        f"CPU `{environment.get('cpu_model') or 'unknown'}` with "
        f"{environment.get('logical_cpus', 'unknown')} logical CPUs; "
        f"platform `{environment.get('platform', 'unknown')}`.",
        f"{profile.get('warmup_runs', 0)} warm-up runs and "
        f"{profile.get('measured_runs', 0)} measured runs per workload.",
        "",
        "| Workload | Input size | Cached pixels | Calculation | Samples | p50 (ms) | p95 (ms) | Max (ms) |",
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
                f"{workload['cached_samples']} | {label} | {value['count']} | "
                f"{1000 * value['p50_seconds']:.3f} | "
                f"{1000 * value['p95_seconds']:.3f} | "
                f"{1000 * value['maximum_seconds']:.3f} |"
            )
    lines.extend((
        "",
        "Combined calculation is the per-run sum of the shared Stage 1+2 transform, "
        "Tone histogram, and Appearance Distribution analysis. No performance gate is applied.",
        "",
    ))
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf8")


__all__ = ("MEASUREMENTS", "summary", "summarize_workloads", "validate_profile", "write_report")
