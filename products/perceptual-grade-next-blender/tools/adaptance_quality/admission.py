"""Verify complete source-bound native evidence for direct Adaptance."""

import hashlib
import json
import math
import struct
from dataclasses import asdict

import numpy as np

from tools.perceptual_grade.reports import cases, full_cases
from tools.perceptual_grade.reports.hdr_metrics import CODE_MAX, DISPLAY, VIEW
from . import baseline, policy


BACKENDS = ("cpu", "software-gpu", "software-gpu-live-auto")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _precision(receipt):
    _require(receipt.get("device") == "GPU" and receipt.get("precision") == "AUTO",
             "The live report requires GPU AUTO precision")
    original, observed = receipt.get("input"), receipt.get("observed")
    _require(_finite(original) and _finite(observed), "Missing live precision witness")
    half, = struct.unpack("e", struct.pack("e", original))
    separation = abs(half-original)
    _require(separation > 0. and abs(observed-half) < .1*separation,
             "The live precision witness does not demonstrate binary16")


def validate(report, *, backend, sources, corpus):
    """Reject incomplete coverage, stale sources or any failed safety/HDR gate."""
    _require(backend in BACKENDS and report.get("backend") == backend, "Unexpected report backend")
    _require(report.get("schema") == 1 and report.get("profile") == "full",
             "Admission requires a full quality report")
    _require(report.get("passed") is True and report.get("complete", True) is True,
             "The quality report did not complete successfully")
    _require(report.get("sources_stable_during_run") is True and report.get("sources") == sources,
             "The quality report sources differ from the current implementations")
    _require(report.get("candidate_id") == "production",
             "The quality report used a different approximation candidate")
    _require(report.get("baseline_revision") == baseline.BASELINE_REVISION,
             "The quality baseline differs from the frozen native solver")
    display = report.get("display", {})
    _require(display.get("display") == DISPLAY and display.get("view") == VIEW
             and display.get("code_max") == CODE_MAX
             and set(display.get("input_spaces", ())) == set(cases.SPACES)
             and bool(display.get("config_sha256"))
             and display.get("integer_quantization") is False
             and display.get("clipping") is False,
             "The report uses a different HDR display transform")

    live = backend == "software-gpu-live-auto"
    contexts = ("compositor_live_auto",) if live else ("shader", "compositor")
    settings = {name: dict(linear=asdict(linear), tone=asdict(tone), color=asdict(color))
                for name, linear, tone, color in corpus}
    expected = {(name, space, context) for name in settings
                for space in cases.SPACES for context in contexts}
    rows = report.get("rows", ())
    keys = [(row.get("case"), row.get("space"), row.get("context")) for row in rows]
    _require(len(keys) == len(set(keys)) and set(keys) == expected,
             "The quality corpus, spaces or contexts are incomplete or duplicated")

    hashes = {}
    for space in cases.SPACES:
        rgba = full_cases.rgba(space, 1024)
        if live:
            rgba[:, 3] = (np.arange(len(rgba)) % 5) * .25
        hashes[space] = hashlib.sha256(rgba.tobytes()).hexdigest()

    for row in rows:
        _require(row.get("passed") is True and row.get("safety_passed") is True,
                 "A native quality row failed")
        # JSON normalizes tuples in settings to lists.
        _require(row.get("settings") == json.loads(json.dumps(settings[row["case"]])),
                 "A row contains different Grade settings")
        _require(row.get("pixels_sha256") == hashes[row["space"]],
                 "A row contains different input samples")
        safety = row.get("safety", {})
        _require(safety.get("finite") is True, "A native output was nonfinite")
        zero_fields = (
            "changed_alpha_pixels", "baseline_validity_mismatches",
            "candidate_validity_mismatches", "changed_validity_pixels",
            "changed_saturation_pixels", "baseline_invalid_max_absolute",
            "candidate_invalid_max_absolute",
        )
        _require(all(safety.get(field) == 0 for field in zero_fields),
                 "Alpha, validity, saturation or invalid-output semantics changed")
        for field in ("baseline_alpha_max_absolute", "candidate_alpha_max_absolute"):
            _require(_finite(safety.get(field)) and safety[field] <= policy.ALPHA_LIMIT,
                     "Alpha preservation failed")
        for field in ("baseline_containment_max_normalized",
                      "candidate_containment_max_normalized"):
            containment_limit = policy.AUTO_CONTAINMENT_LIMIT if live else policy.CONTAINMENT_LIMIT
            _require(_finite(safety.get(field)) and safety[field] <= containment_limit,
                     "Output containment failed")
        if live:
            _require(row.get('policy', {}).get('precision') == 'AUTO',
                     'The live comparison did not apply GPU AUTO precision policy')
            containment_worsening = safety.get('containment_max_worsening_normalized')
            _require(_finite(containment_worsening)
                     and containment_worsening <= policy.CONTAINMENT_LIMIT,
                     'Output containment worsened under GPU AUTO precision')
        worsening = row.get("hdr", {}).get("candidate", {}).get("worsening", {}).get("max")
        _require(_finite(worsening) and worsening <= policy.HDR_WORSENING_LIMIT,
                 "The one-code signed HDR worsening gate failed")

        if live:
            _precision(row.get("precision", {}))
        elif np.any(np.asarray(settings[row["case"]]["color"]["adaptance"])):
            local = row.get("local_diagnostics", ())
            _require(len(local) == 2 and {item.get("variant") for item in local}
                     == {"baseline", "candidate"}, "Missing paired local Adaptance evidence")
            for item in local:
                _require(item.get("passed") is True and item.get("finite") is True
                         and item.get("no_false_saturation") is True
                         and item.get("state", {}).get("significant_sign_mismatches") == 0,
                         "Local Adaptance finiteness, saturation or significant sign failed")
    if live:
        _precision(report.get("precision", {}))
    return True
