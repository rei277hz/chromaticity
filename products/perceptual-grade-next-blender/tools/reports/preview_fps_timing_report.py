"""Summarize source frames confirmed in Blender's interactive preview."""

from itertools import combinations, pairwise
import json
from math import ceil, isfinite
from pathlib import Path

from .full_image_timing_report import _verify_precision
from .shader_display_timing_report import summary as timing_summary


SIZES = ((1920, 1080), (3840, 2160))
SMOKE_SIZE = (320, 180)
FOCUSED_SIZE = (3840, 2160)
MODES = ("material", "rendered", "cpu_full", "gpu_full", "gpu_half")
FOCUSED_MODES = ("cpu_full", "gpu_full")
DEMANDS = (30, 60)
PROFILE_CASES = {
    "full": (SIZES, MODES, DEMANDS),
    "focused": ((FOCUSED_SIZE,), FOCUSED_MODES, DEMANDS),
    "smoke": ((SMOKE_SIZE,), MODES, (30,)),
}
WORKLOADS = ("bypass", "grade")
DISPLAY_SIZE = (1920, 1080)
SPACE = "Linear Rec.2020"
WINDOW_SECONDS = {"full": 30, "focused": 30, "smoke": 4}
WARMUP_SECONDS = 3
CAPTURE_INTERVAL_MS = 4
MODE_LABELS = {
    "material": "Material Preview", "rendered": "Eevee Rendered viewport",
    "cpu_full": "Compositor Viewer CPU full", "gpu_full": "Compositor Viewer GPU full",
    "gpu_half": "Compositor Viewer GPU Auto (half verified)",
}

RGB_TOLERANCE = 4
FRAME_LIMIT = 8**4
NS_PER_SECOND = 1_000_000_000
REPORT_SCHEMA = 5
SEQUENCE_REQUEST_ID = "sequence"
BANK_PREPARATION_SAMPLES = 5
BANK_PREPARATION_FPS_RATIO = 0.5
BANK_ROLES = ("parameter",)
BANK_INCLUDED_COMPONENTS = (
    "grade_settings_snapshot", "numerical_preparation", "parameter_image",
    "image_write", "image_packing", "signatures", "verification",
)
BANK_EXCLUDED_COMPONENTS = (
    "scheduler", "kernel_rebuild", "selector_delivery", "candidate_restore",
)
LINEAR_SETTINGS_FIELDS = {"exposure", "source_xy", "balance", "spread", "heading", "matrix"}
TONE_SETTINGS_FIELDS = {
    "input_nits", "fit", "reference_nits", "peak_nits", "black_compression_nits",
}
WARP_ANCHOR_FIELDS = {
    "exposure_stops", "radial_spread", "radial_hue_offset",
    "perpendicular_spread", "perpendicular_hue_offset",
}
ADAPTANCE_SETTINGS_FIELDS = {"targets", "half_influence_saturation"}
OUTPUT_SETTINGS_FIELDS = {
    "limit_to_gamut", "magenta_threshold", "magenta_limit", "yellow_threshold",
    "yellow_limit", "cyan_threshold", "cyan_limit", "roll_off",
}
APPEARANCE_SETTINGS_FIELDS = {
    "saturation_contrast", "saturation_pivot", "shadow_chroma",
    "highlight_chroma", "tone_crossover", "tone_crossover_width",
}


def _is_rgb(color):
    return (isinstance(color, (list, tuple)) and len(color) == 3
            and all(type(value) in (int, float) and isfinite(value) and 0 <= value <= 255
                    for value in color))


def _rgb_distance(first, second):
    return max(abs(left - right) for left, right in zip(first, second))


def _validate_palette(palette):
    if (not isinstance(palette, (list, tuple)) or len(palette) != 5
            or any(not isinstance(patch, (list, tuple)) or len(patch) != count
                   or not all(_is_rgb(color) for color in patch)
                   for patch, count in zip(palette, (8, 8, 8, 8, 1)))):
        raise ValueError("Expected four octal palettes and one Grade witness color")
    for patch in palette[:4]:
        if any(_rgb_distance(first, second) <= 2 * RGB_TOLERANCE
               for first, second in combinations(patch, 2)):
            raise ValueError("Frame palette colors overlap within the capture tolerance")


def decode_frame(observed, palette):
    """Decode a capture against an already validated palette."""
    if (not isinstance(observed, (list, tuple)) or len(observed) != 5
            or not all(_is_rgb(color) for color in observed)):
        return None
    frame = 0
    for position, (actual, expected) in enumerate(zip(observed, palette)):
        matches = [digit for digit, color in enumerate(expected)
                   if _rgb_distance(actual, color) <= RGB_TOLERANCE]
        if len(matches) != 1:
            return None
        # The fixed Grade witness has a single color, with index zero.
        frame += matches[0] * 8**position
    return frame or None


def _timestamp(value):
    return type(value) is int and value >= 0


def _capture_interval(capture):
    start, end = capture["start_ns"], capture["end_ns"]
    if not _timestamp(start) or not _timestamp(end) or end < start:
        raise ValueError("Invalid capture timestamps")
    return start, end


def _timeline_entries(timeline, playback_start):
    issued = {1: playback_start}
    previous_frame, previous_time = 1, playback_start
    for entry in timeline:
        frame, time = entry["frame"], entry["time_ns"]
        if (type(frame) is not int or not previous_frame <= frame < FRAME_LIMIT
                or not _timestamp(time) or time < previous_time):
            raise ValueError("Timeline frame IDs and timestamps must advance without wrapping")
        issued.setdefault(frame, time)
        previous_frame, previous_time = frame, time
    return issued


def _capture_metrics(case, duration):
    start, end, playback_start = (case[field] for field in
                                   ("started_ns", "ended_ns", "playback_started_ns"))
    if (not all(_timestamp(value) for value in (start, end, playback_start))
            or end - start != duration * NS_PER_SECOND
            or start - playback_start < WARMUP_SECONDS * NS_PER_SECOND):
        raise ValueError("Incorrect preview measurement window or warm-up")
    palette = case["palette"]
    _validate_palette(palette)
    calibration = case["calibration_capture"]
    _, calibration_end = _capture_interval(calibration)
    if (calibration.get("request_id") != SEQUENCE_REQUEST_ID or calibration_end > playback_start
            or decode_frame(calibration["observed"], palette) != 1):
        raise ValueError("Expected a verified capture of frame 1 before playback")

    issued = _timeline_entries(case["timeline"], playback_start)
    measured_issued = {frame for frame, time in issued.items() if start <= time < end}
    before_window = max(frame for frame, time in issued.items() if time < start)
    reached = max(measured_issued, default=before_window)
    latest_frame = 1
    prior_end = 0
    capture_ends = []
    deliveries = []
    observed_issued = set()
    repeated = invalid = unissued = regressed = 0

    for capture in case["captures"]:
        if capture.get("request_id") != SEQUENCE_REQUEST_ID:
            continue
        capture_start, capture_end = _capture_interval(capture)
        if capture_start < prior_end:
            raise ValueError("Capture intervals overlap or are out of order")
        prior_end = capture_end
        if capture_start < playback_start or capture_end > end:
            continue
        frame = decode_frame(capture["observed"], palette)
        valid = frame in issued and issued[frame] <= capture_end
        if capture_end <= start:
            if valid:
                latest_frame = max(latest_frame, frame)
            continue
        if capture_start < start:
            continue

        capture_ends.append(capture_end)
        if frame is None:
            invalid += 1
        elif not valid:
            unissued += 1
        elif frame == latest_frame:
            repeated += 1
            observed_issued.add(frame)
        elif frame < latest_frame:
            regressed += 1
        else:
            latest_frame = frame
            observed_issued.add(frame)
            deliveries.append({"frame": frame, "capture_end_ns": capture_end})

    if not capture_ends:
        raise ValueError("No X11 captures fall inside the measurement window")
    coverage_gaps = tuple(right - left for left, right in pairwise((start, *capture_ends, end)))
    requested_period_ns = (NS_PER_SECOND + case["fps"] - 1) // case["fps"]
    intervals = ((right["capture_end_ns"] - left["capture_end_ns"]) / NS_PER_SECOND
                 for left, right in pairwise(deliveries))
    frame_delays = ((delivery["capture_end_ns"] - issued[delivery["frame"]]) / NS_PER_SECOND
                    for delivery in deliveries)
    return {
        "duration_seconds": duration,
        "delivered_fps": len(deliveries) / duration,
        "deliveries": deliveries,
        "timeline_frames": len(measured_issued),
        "timeline_fps": len(measured_issued) / duration,
        "timeline_skips": reached - before_window - len(measured_issued),
        "unobserved_timeline_frames": len(measured_issued - observed_issued),
        "capture_count": len(capture_ends),
        "repeated_captures": repeated,
        "unclassified_captures": invalid,
        "unissued_captures": unissued,
        "regressed_captures": regressed,
        "visible_frame_intervals": timing_summary(intervals),
        "timeline_to_confirmed_frame": timing_summary(frame_delays),
        "capture_gaps": timing_summary(gap / NS_PER_SECOND for gap in coverage_gaps),
        "sampling_limited": max(coverage_gaps) > requested_period_ns,
    }


def _case_metrics(case, duration):
    mode, workload = case["mode"], case["workload"]
    environment = case["environment"]
    fields = ("renderer", "gpu_backend", "blender", "blender_build", "cpu")
    if (not isinstance(environment, dict)
            or not all(isinstance(environment.get(field), str) and environment[field] for field in fields)
            or "llvmpipe" not in environment["renderer"].lower()):
        raise ValueError("Expected Blender, CPU and Mesa llvmpipe identification")
    x, y, width, height = case["preview_region"]
    window_width, window_height = case["window_size"]
    if (not all(type(value) is int for value in (x, y, width, height, window_width, window_height))
            or not (0 <= x < x + width <= window_width <= DISPLAY_SIZE[0]
                    and 0 <= y < y + height <= window_height <= DISPLAY_SIZE[1])):
        raise ValueError("Preview region must be inside the measured window and display")
    if not isinstance(case["source_identity"], str) or not case["source_identity"]:
        raise ValueError("Missing source sequence identity")
    if case.get("working_space") != SPACE:
        raise ValueError(f"Expected {SPACE} working space")
    settings = case["grade_settings"]
    if (not isinstance(settings, dict) or not settings
            or case.get("grade_muted") is not (workload == "bypass")):
        raise ValueError("Grade settings do not match the workload")
    precision_mode = "shader" if mode in ("material", "rendered") else mode
    try:
        _verify_precision(precision_mode, case["precision_evidence"])
    except (KeyError, TypeError) as error:
        raise ValueError("Missing or invalid Compositor precision evidence") from error
    return _capture_metrics(case, duration)


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def _finite_vector(value, length):
    return (isinstance(value, (list, tuple)) and len(value) == length
            and all(_finite_number(item) for item in value))


def _finite_rows(value, rows, columns):
    return (isinstance(value, (list, tuple)) and len(value) == rows
            and all(_finite_vector(row, columns) for row in value))


def _complete_grade_snapshot(settings):
    if (not isinstance(settings, dict) or set(settings) != {
            "linear", "tone", "warp", "adaptance", "appearance", "output", "space",
    }
            or settings.get("space") != SPACE):
        return False
    linear = settings["linear"]
    tone = settings["tone"]
    warp = settings["warp"]
    adaptance = settings["adaptance"]
    appearance = settings["appearance"]
    output = settings["output"]
    if (not isinstance(linear, dict) or set(linear) != LINEAR_SETTINGS_FIELDS
            or not _finite_number(linear.get("exposure"))
            or not _finite_vector(linear.get("source_xy"), 2)
            or not all(_finite_vector(linear.get(field), 2)
                       for field in ("balance", "spread", "heading"))
            or (linear.get("matrix") is not None
                and not _finite_rows(linear["matrix"], 3, 3))):
        return False
    if (not isinstance(tone, dict) or set(tone) != TONE_SETTINGS_FIELDS
            or not _finite_vector(tone.get("input_nits"), 3)
            or not all(_finite_number(tone.get(field)) for field in TONE_SETTINGS_FIELDS
                       if field != "input_nits")
            or isinstance(tone.get("fit"), bool)
            or not _finite_number(tone.get("fit"))
            or tone["fit"] not in (-2, -1, 0, 1, 2)):
        return False
    if (not isinstance(warp, dict)
            or set(warp) != WARP_ANCHOR_FIELDS | {"half_influence_saturation"}
            or any(not _finite_vector(warp.get(field), 6) for field in WARP_ANCHOR_FIELDS)
            or not _finite_number(warp.get("half_influence_saturation"))):
        return False
    if (not isinstance(adaptance, dict) or set(adaptance) != ADAPTANCE_SETTINGS_FIELDS
            or not _finite_rows(adaptance.get("targets"), 4, 2)
            or not _finite_number(adaptance.get("half_influence_saturation"))):
        return False
    if (not isinstance(appearance, dict) or set(appearance) != APPEARANCE_SETTINGS_FIELDS
            or not all(_finite_number(appearance.get(field))
                       for field in APPEARANCE_SETTINGS_FIELDS)):
        return False
    if (not isinstance(output, dict) or set(output) != OUTPUT_SETTINGS_FIELDS
            or type(output["limit_to_gamut"]) is not bool
            or not all(_finite_number(output.get(field)) for field in OUTPUT_SETTINGS_FIELDS - {"limit_to_gamut"})):
        return False
    for field, low, high in (
        ("magenta_threshold", 0., 1.), ("yellow_threshold", 0., 1.),
        ("cyan_threshold", 0., 1.), ("magenta_limit", 1., 2.),
        ("yellow_limit", 1., 2.), ("cyan_limit", 1., 2.), ("roll_off", .5, 4.),
    ):
        if not low <= output[field] <= high:
            return False
    return True


def _bank_preparation_metrics(preparation, grade_settings, rows):
    samples = preparation.get("samples_seconds") if isinstance(preparation, dict) else None
    sample_settings = preparation.get("sample_settings") if isinstance(preparation, dict) else None
    sample_signatures = preparation.get("sample_signatures") if isinstance(preparation, dict) else None
    if (not isinstance(preparation, dict)
            or preparation.get("grade_settings") != grade_settings
            or type(preparation.get("sample_count")) is not int
            or preparation["sample_count"] != BANK_PREPARATION_SAMPLES
            or not isinstance(samples, (list, tuple))
            or preparation["sample_count"] != len(samples)
            or not isinstance(sample_settings, (list, tuple))
            or preparation["sample_count"] != len(sample_settings)
            or not isinstance(sample_signatures, (list, tuple))
            or preparation["sample_count"] != len(sample_signatures)
            or preparation.get("roles") != list(BANK_ROLES)
            or preparation.get("included_components") != list(BANK_INCLUDED_COMPONENTS)
            or preparation.get("excluded_components") != list(BANK_EXCLUDED_COMPONENTS)
            or type(preparation.get("active_bank")) is not int
            or preparation.get("active_bank") not in (0, 1)
            or type(preparation.get("candidate_bank")) is not int
            or preparation.get("candidate_bank") not in (0, 1)
            or preparation["active_bank"] == preparation["candidate_bank"]):
        raise ValueError("Missing or invalid inactive candidate-bank preparation metadata")
    if any(not _complete_grade_snapshot(settings) for settings in sample_settings):
        raise ValueError("Candidate-bank samples must include complete Grade settings snapshots")
    try:
        settings_tokens = tuple(json.dumps(
            settings, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ) for settings in sample_settings)
    except (TypeError, ValueError) as error:
        raise ValueError("Candidate-bank settings snapshots must be finite JSON data") from error
    if len(set(settings_tokens)) != BANK_PREPARATION_SAMPLES:
        raise ValueError("Candidate-bank preparation must use distinct settings for every sample")
    if (any(not isinstance(signature, str) or len(signature) != 64
            or any(character not in "0123456789abcdef" for character in signature)
            for signature in sample_signatures)
            or len(set(sample_signatures)) != BANK_PREPARATION_SAMPLES):
        raise ValueError("Candidate-bank preparation requires distinct complete signatures")
    if (not samples
            or any(type(value) not in (int, float) or not isfinite(value) or value <= 0.
                   for value in samples)):
        raise ValueError("Candidate-bank preparation samples must be finite positive durations")
    p95 = sorted(samples)[ceil(.95 * len(samples)) - 1]
    derived_fps = 1. / p95
    if not isfinite(derived_fps):
        raise ValueError("Candidate-bank preparation FPS must be finite")
    comparisons = []
    for row in rows:
        delivered_fps = row["grade"]["delivered_fps"]
        minimum_fps = BANK_PREPARATION_FPS_RATIO * delivered_fps
        passed = derived_fps >= minimum_fps
        comparison = {
            "width": row["width"], "height": row["height"],
            "mode": row["mode"], "fps": row["fps"],
            "grade_delivered_fps": delivered_fps,
            "minimum_bank_preparation_fps": minimum_fps,
            "passed": passed,
        }
        comparisons.append(comparison)
        row["bank_preparation_fps"] = derived_fps
        row["minimum_bank_preparation_fps"] = minimum_fps
        row["bank_preparation_passed"] = passed
    return {
        "sample_count": len(samples),
        "unique_settings": len(set(settings_tokens)),
        "unique_signatures": len(set(sample_signatures)),
        "p95_seconds": p95,
        "derived_fps": derived_fps,
        "required_fps": max((item["minimum_bank_preparation_fps"] for item in comparisons),
                             default=0.),
        "passed": all(item["passed"] for item in comparisons),
        "comparisons": comparisons,
    }


def summarize_report(report):
    profile = report["profile"]
    if report["schema"] != REPORT_SCHEMA or profile not in WINDOW_SECONDS:
        raise ValueError("Unknown interactive preview benchmark schema or profile")
    if (not isinstance(report.get("run_id"), str) or not report["run_id"]
            or not isinstance(report.get("worker_image"), str) or not report["worker_image"]
            or not isinstance(report.get("extension_sha256"), str)
            or len(report["extension_sha256"]) != 64
            or any(value not in "0123456789abcdef" for value in report["extension_sha256"].lower())
            or type(report.get("threads_requested")) is not int or report["threads_requested"] < 1):
        raise ValueError("Missing run, worker, extension, or thread metadata")
    sizes, modes, demands = PROFILE_CASES[profile]
    keys = [(w, h, mode, fps) for w, h in sizes for mode in modes for fps in demands]
    required = {(*key, workload) for key in keys for workload in WORKLOADS}
    cases = {}
    for case in report["cases"]:
        width, height, fps = (case[field] for field in ("width", "height", "fps"))
        key = (width, height, case["mode"], fps, case["workload"])
        if key not in required or key in cases or any(type(value) is not int for value in (width, height, fps)):
            raise ValueError(f"Unexpected or duplicate preview case {key}")
        cases[key] = case
    if missing := required - cases.keys():
        raise ValueError(f"Missing preview cases {sorted(missing)}")

    rows = []
    source_identities = {}
    grade_settings = None
    for width, height, mode, fps in keys:
        key = (width, height, mode, fps)
        direct, graded = (cases[key + (workload,)] for workload in WORKLOADS)
        row = {"width": width, "height": height, "mode": mode, "fps": fps,
               "preview_region": direct["preview_region"], "window_size": direct["window_size"]}
        for case in (direct, graded):
            try:
                row[case["workload"]] = _case_metrics(case, WINDOW_SECONDS[profile])
            except ValueError as error:
                raise ValueError(f"{key} {case['workload']}: {error}") from error
        identity = source_identities.setdefault((width, height), direct["source_identity"])
        if direct["source_identity"] != identity or graded["source_identity"] != identity:
            raise ValueError(f"{key}: cases must use the same source sequence for each input size")
        if any(direct[field] != graded[field] for field in ("preview_region", "window_size", "environment")):
            raise ValueError(f"{key}: paired previews must use the same geometry and environment")
        if grade_settings is None:
            grade_settings = graded["grade_settings"]
        if direct["grade_settings"] != grade_settings or graded["grade_settings"] != grade_settings:
            raise ValueError(f"{key}: all cases must use the same Grade settings")
        if _rgb_distance(direct["palette"][4][0], graded["palette"][4][0]) <= 2 * RGB_TOLERANCE:
            raise ValueError(f"{key}: the fixed witness must distinguish connected from bypassed Grade")
        rows.append(row)
    if report.get("bank_preparation") is None:
        if profile != "focused":
            raise ValueError("This preview profile requires inactive-bank preparation evidence")
        for row in rows:
            row["bank_preparation_fps"] = None
            row["minimum_bank_preparation_fps"] = None
            row["bank_preparation_passed"] = None
    else:
        _bank_preparation_metrics(report["bank_preparation"], grade_settings, rows)
    return rows


def write_report(output_dir, report):
    rows = summarize_report(report)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bank_summary = None
    if report.get("bank_preparation") is not None:
        bank_summary = _bank_preparation_metrics(
            report["bank_preparation"],
            next(case["grade_settings"] for case in report["cases"]
                 if case["workload"] == "grade"), rows)
    (output / "report.json").write_text(
        json.dumps({**report, "summary": rows,
                    "bank_preparation_summary": bank_summary}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    hosts = sorted({tuple(case["environment"][field] for field in
                          ("blender", "blender_build", "cpu", "renderer", "gpu_backend"))
                    for case in report["cases"]})
    lines = ["# Interactive preview FPS", "",
             f"Run `{report['run_id']}` measured the {report['profile']} profile in {SPACE} "
             f"on a {DISPLAY_SIZE[0]}x{DISPLAY_SIZE[1]} Xvfb display.", ""]
    for blender, build, cpu, renderer, backend in hosts:
        lines.append(f"- Blender {blender} ({build}) on {cpu} with {renderer} ({backend}).")
    lines += ["", "FPS counts distinct, advancing source frames verified in the preview during "
              "the measuring window. Compositor measurements use the Viewer in the Image Editor. "
              "An asterisk marks a lower bound where the capture gap exceeded one requested frame "
              "period. Frame gaps use capture completion times. The JSON report includes timeline "
              "skips, unobserved source frames, repeated captures, sampling gaps, and the delay "
              "from timeline frame evaluation to its first confirmed preview capture.",
              (f"Full inactive-bank preparation measured {bank_summary['sample_count']} samples. "
               f"It used {bank_summary['unique_settings']} distinct Grade settings snapshots. "
               f"Its p95 is {bank_summary['p95_seconds'] * 1000:.1f} ms "
               f"({bank_summary['derived_fps']:.2f} derived FPS), against a required "
               f"{bank_summary['required_fps']:.2f} FPS for half of the fastest Grade preview row. "
               f"Rate requirement: {'PASS' if bank_summary['passed'] else 'FAIL'}.")
              if bank_summary is not None else
              "Inactive-bank preparation was not measured in this focused playback profile.", "",
              "| Source | Preview | Region | Requested FPS | Bypassed FPS | Grade FPS | "
              "Bypassed p95 gap (ms) | Grade p95 gap (ms) | Bank prep FPS | "
              "Minimum bank prep FPS | Gate |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        _, _, width, height = row["preview_region"]
        values = [f"{row['width']}x{row['height']}", MODE_LABELS[row["mode"]],
                  f"{width}x{height}", str(row["fps"])]
        for workload in WORKLOADS:
            case = row[workload]
            mark = "*" if case["sampling_limited"] else ""
            values.append(f"{case['delivered_fps']:.2f}{mark}")
        for workload in WORKLOADS:
            intervals = row[workload]["visible_frame_intervals"]
            values.append(f"{intervals['p95_seconds'] * 1000:.1f}" if intervals else "-")
        if row["bank_preparation_fps"] is None:
            values.extend(("n/a", "n/a", "n/a"))
        else:
            values.extend((f"{row['bank_preparation_fps']:.2f}",
                           f"{row['minimum_bank_preparation_fps']:.2f}",
                           "PASS" if row["bank_preparation_passed"] else "FAIL"))
        lines.append("| " + " | ".join(values) + " |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
