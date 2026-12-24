"""Verify full-image Grade observations and summarize first and warm evaluations."""

import json
import math
from pathlib import Path
from statistics import median
import struct


SIZES = ((1024, 1024), (1920, 1080), (2048, 2048), (3840, 2160), (4096, 4096))
SMOKE_SIZE = (64, 48)
MODES = ("shader", "cpu_full", "gpu_full", "gpu_half")
WORKLOADS = ("grade", "passthrough")
SPACE = "Linear Rec.2020"
SAMPLE_COUNT = 4
MODE_LABELS = {
    "shader": "Shading (Eevee)", "cpu_full": "Compositor CPU full",
    "gpu_full": "Compositor GPU full", "gpu_half": "Compositor GPU half",
}


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def witness_matches(mode, workload, expected, observed):
    """Test a scene-linear RGBA probe against its independent expected value."""
    if len(expected) != 4 or len(observed) != 4 or expected[3] != 1.0:
        return False
    if not all(_finite(value) for color in (expected, observed) for value in color):
        return False
    if workload == "passthrough":
        relative, absolute = .001, .0002
    elif mode == "gpu_half":
        relative, absolute = .04, .004
    else:
        relative, absolute = .015, .0015
    return (abs(expected[3] - observed[3]) <= .0002
            and all(abs(wanted - actual) <= absolute + relative * abs(wanted)
                    for wanted, actual in zip(expected[:3], observed[:3])))


def _verify_precision(mode, evidence):
    if mode == "shader":
        if evidence is not None:
            raise ValueError("Unexpected compositor precision evidence in a shader case")
        return
    settings = {"cpu_full": ("CPU", "FULL"), "gpu_full": ("GPU", "FULL"),
                "gpu_half": ("GPU", "AUTO")}
    if not evidence or (evidence["device"], evidence["precision"]) != settings[mode]:
        raise ValueError(f"{mode}: missing precision evidence for the requested compositor mode")
    original, observed = evidence["input"], evidence["observed"]
    if not _finite(original) or not _finite(observed) or abs(original) > 65504:
        raise ValueError(f"{mode}: invalid precision witness")
    half, = struct.unpack("e", struct.pack("e", original))
    separation = abs(half - original)
    if separation == 0:
        raise ValueError(f"{mode}: precision witness cannot distinguish half and full")
    expected = half if mode == "gpu_half" else original
    if abs(observed - expected) > separation * .1:
        raise ValueError(f"{mode}: observed precision witness {observed} differs from {expected}")


def _summary(samples, key):
    return {"first_seconds": samples[0][key],
            "warm_median_seconds": median(sample[key] for sample in samples[1:])}


def _case_summary(case):
    width, height = case["width"], case["height"]
    mode, workload = case["mode"], case["workload"]
    environment = case["environment"]
    if ("llvmpipe" not in environment["renderer"].lower()
            or not environment["blender"] or not environment["cpu"]):
        raise ValueError("Missing Blender, CPU, or Mesa llvmpipe identification")
    if case["space"] != SPACE:
        raise ValueError(f"Expected {SPACE} working space")
    _verify_precision(mode, case["precision_evidence"])
    samples = case["samples"]
    if len(samples) != SAMPLE_COUNT:
        raise ValueError("Each case requires an initial evaluation and three warm evaluations")
    earlier = []
    for index, sample in enumerate(samples):
        if (type(sample["index"]) is not int or sample["index"] != index
                or tuple(sample["dimensions"]) != (width, height)):
            raise ValueError("Incorrect sample ordinal or output dimensions")
        elapsed, evaluation = sample["request_seconds"], sample["evaluation_seconds"]
        if not _finite(elapsed) or elapsed <= 0:
            raise ValueError("Expected a finite positive request duration")
        if mode == "shader":
            if evaluation is not None:
                raise ValueError("Shader sample contains a compositor evaluation duration")
        elif not _finite(evaluation) or not 0 < evaluation <= elapsed:
            raise ValueError("Compositor evaluation must be positive and within its request duration")
        observed = {}
        expected = {}
        for probe in sample["witnesses"]:
            x, y = probe["xy"]
            if (type(x) is not int or type(y) is not int or not 0 <= x < width
                    or not 0 <= y < height or (x, y) in observed):
                raise ValueError("Invalid spatial witness coordinates")
            observed[x, y], expected[x, y] = probe["observed"], probe["expected"]
            if not witness_matches(mode, workload, expected[x, y], observed[x, y]):
                raise ValueError(f"{mode} {workload}: pixel {(x, y)} differs from expected output")
        if len(observed) < 2 or (earlier and observed.keys() != earlier[0].keys()):
            raise ValueError("Each sample must cover the same set of spatial witnesses")
        for previous in earlier:
            if all(witness_matches(mode, workload, expected[xy], previous[xy]) for xy in expected):
                raise ValueError("Witnesses cannot distinguish this sample from a previous output")
        earlier.append(observed)
    return {"request": _summary(samples, "request_seconds"),
            "evaluation": None if mode == "shader" else _summary(samples, "evaluation_seconds")}


def summarize_report(report):
    if report["schema"] != 1 or report["profile"] not in ("full", "smoke"):
        raise ValueError("Unknown full-image benchmark schema or profile")
    sizes = SIZES if report["profile"] == "full" else (SMOKE_SIZE,)
    required = {(w, h, mode, workload) for w, h in sizes for mode in MODES for workload in WORKLOADS}
    cases = {}
    for case in report["cases"]:
        key = case["width"], case["height"], case["mode"], case["workload"]
        if key not in required or key in cases or any(type(n) is not int for n in key[:2]):
            raise ValueError(f"Unexpected or duplicate full-image benchmark case {key}")
        cases[key] = case
    if cases.keys() != required:
        raise ValueError(f"Missing full-image benchmark cases {sorted(required - cases.keys())}")
    rows = []
    for width, height in sizes:
        for mode in MODES:
            row = {"width": width, "height": height, "mode": mode}
            pair = [cases[width, height, mode, workload] for workload in WORKLOADS]
            for case in pair:
                row[case["workload"]] = _case_summary(case)
            for graded, direct in zip(pair[0]["samples"], pair[1]["samples"]):
                graded_pixels = {tuple(p["xy"]): p["expected"] for p in graded["witnesses"]}
                direct_pixels = {tuple(p["xy"]): p["observed"] for p in direct["witnesses"]}
                if graded_pixels.keys() != direct_pixels.keys() or all(
                        witness_matches(mode, "grade", value, direct_pixels[xy])
                        for xy, value in graded_pixels.items()):
                    raise ValueError("Paired witnesses must distinguish Grade from passthrough")
            rows.append(row)
    return rows


def write_report(output_dir, report):
    rows = summarize_report(report)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps({**report, "summary": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    hosts = sorted({(case["environment"]["blender"], case["environment"]["cpu"],
                     case["environment"]["renderer"]) for case in report["cases"]})
    lines = ["# Full-image Grade timing", "",
             f"Run `{report['run_id']}` measured the {report['profile']} profile in {SPACE}.", ""]
    for blender, cpu, renderer in hosts:
        lines += [f"* Blender {blender} on {cpu} with {renderer}."]
    lines += ["", "Each row pairs a fixed nonidentity Grade with a direct image passthrough. "
              "The warm value is the median of three fresh-input evaluations following the first.", ""]
    for key, title, explanation in (
            ("request", "Request to completed image",
             "Seconds from the Eevee render call or live Compositor request to completion. "
             "Probe verification and Shader EXR readback run after the timer stops."),
            ("evaluation", "Live Compositor evaluation",
             "Seconds between Blender's composite pre and post callbacks for the verified image. "
             "GPU half uses the live Viewer with Blender's AUTO precision.")):
        lines += [f"## {title}", "", explanation, "",
                  "| Image size | Mode | Grade first (s) | Grade warm (s) | "
                  "Passthrough first (s) | Passthrough warm (s) |", "|---|---|---:|---:|---:|---:|"]
        for row in rows:
            if row["grade"][key] is None:
                continue
            values = [row[workload][key][stat] for workload in WORKLOADS
                      for stat in ("first_seconds", "warm_median_seconds")]
            times = " | ".join(f"{value:.6f}" for value in values)
            lines.append(f"| {row['width']} x {row['height']} | {MODE_LABELS[row['mode']]} | {times} |")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
