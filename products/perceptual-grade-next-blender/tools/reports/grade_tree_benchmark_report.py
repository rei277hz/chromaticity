"""Validate, summarize, and compare installed Grade tree benchmark observations."""

import json
from math import isfinite
from pathlib import Path
from statistics import median


SCHEMA = 1
TREE_TYPES = ("ShaderNodeTree", "CompositorNodeTree")
NODE_BUCKETS = {
    "stage_1_linear", "stage_2_tone", "stage_3_color", "parameter_binding_aux",
    "group_endpoints_aux", "output_projection_guard_aux", "alpha_restore_aux",
    "scope_plot_support_aux",
}
NODE_COMPONENTS = {
    "web", "adaptance", "scale", "chart_state", "hk_repair", "remaining_color",
}
ROLE_BANKS = {
    "parameter": (0, 1),
    "web": (0, 1),
    "web_toe": (0, 1),
    "adaptance": (0, 1),
    "boundary_seed": (None,),
    "adaptance_inverse": (None,),
}
PHASES = ("edit_seconds", "preparation_seconds", "publication_seconds", "total_seconds")
NODE_LIMIT_EXCLUSIVE = 1000
BANK_IMAGE_LIMIT_BYTES = 10 * 1024 * 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _count(value):
    return type(value) is int and value >= 0


def _duration(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _inventory(tree):
    counts = tree["node_counts"]
    _require(counts.keys() == NODE_BUCKETS and all(_count(n) for n in counts.values())
             and type(tree["node_total"]) is int and sum(counts.values()) == tree["node_total"],
             "Node attribution does not match the measured tree")
    components = tree.get("node_components")
    if components is not None:
        _require(components.keys() == NODE_COMPONENTS and all(_count(n) for n in components.values())
                 and sum(components.values()) == counts["stage_3_color"],
                 "Stage 3 Color detail does not match its aggregate node count")
    images = {}
    for image in tree["images"]:
        role, bank = image["role"], image["bank"]
        _require(role in ROLE_BANKS and bank in ROLE_BANKS[role]
                 and (bank is None or type(bank) is int) and (role, bank) not in images,
                 "Helper image inventory has an unexpected or duplicate role and bank")
        width, height, channels = (image[key] for key in ("width", "height", "channels"))
        _require(all(type(n) is int and n > 0 for n in (width, height, channels))
                 and channels == 4 and image["format"] == "RGBA32F"
                 and type(image["bytes"]) is int
                 and image["bytes"] == width * height * channels * 4,
                 "Helper image dimensions and RGBA32F byte count disagree")
        images[role, bank] = image
    present_roles = {role for role, _bank in images}
    required_roles = set(ROLE_BANKS)
    if tree["tree_type"] == "CompositorNodeTree":
        required_roles.remove("adaptance_inverse")
    _require(present_roles == required_roles,
             "Helper image inventory is missing or has unexpected roles")
    role_bytes = {}
    for role, banks in ROLE_BANKS.items():
        if role not in present_roles:
            continue
        _require(all((role, bank) in images for bank in banks),
                 f"Helper image inventory is missing {role}")
        sizes = {(images[role, bank]["width"], images[role, bank]["height"]) for bank in banks}
        _require(len(sizes) == 1, f"Helper image bank dimensions disagree for {role}")
        role_bytes[role] = images[role, banks[0]]["bytes"]
    return role_bytes


def _sample(sample, role_bytes):
    _require(all(_duration(sample.get(key)) for key in PHASES), "Invalid edit phase timing")
    _require(sum(sample[key] for key in PHASES[:-1]) <= sample["total_seconds"] + 1e-9,
             "Edit phases exceed the measured wall time")
    components = sample["components"]
    _require(bool(components) and all(_duration(value) for value in components.values()),
             "Invalid preparation component timing")
    roles = sample["roles"]
    _require(roles.keys() == role_bytes.keys(), "Helper role measurements are incomplete")
    for role, values in roles.items():
        preparation = values["preparation_seconds"]
        _require(_duration(preparation) or (ROLE_BANKS[role] == (None,) and preparation is None),
                 f"Invalid preparation timing for {role}")
        writes = values["writes"]
        _require(_count(writes) and type(values["bytes_written"]) is int
                 and values["bytes_written"] == writes * role_bytes[role]
                 and all(_duration(values[key]) for key in ("write_seconds", "pack_seconds"))
                 and (writes > 0 or values["write_seconds"] == values["pack_seconds"] == 0)
                 and all(type(values[key]) is bool for key in ("changed", "replaced")),
                 f"Invalid helper image activity for {role}")
        if role == "adaptance_inverse":
            _require(writes == 0 and values["bytes_written"] == 0
                     and values["write_seconds"] == 0 and values["pack_seconds"] == 0
                     and not values["changed"] and not values["replaced"],
                     "Immutable Adaptance lookup must not be edited during preparation")


def _summarize_role(samples, role):
    observations = [sample["roles"][role] for sample in samples]
    preparation = [row["preparation_seconds"] for row in observations
                   if row["preparation_seconds"] is not None]
    return {
        "preparation_samples": len(preparation),
        "preparation_seconds": median(preparation) if preparation else None,
        "write_seconds": median(row["write_seconds"] for row in observations),
        "pack_seconds": median(row["pack_seconds"] for row in observations),
        "writes": median(row["writes"] for row in observations),
        "bytes_written": median(row["bytes_written"] for row in observations),
        "changed_samples": sum(row["changed"] for row in observations),
        "replaced_samples": sum(row["replaced"] for row in observations),
        "reused_samples": sum(row["writes"] == 0 and not row["replaced"] for row in observations),
    }


def _summarize_case(case, sample_count, role_bytes):
    samples = case["samples"]
    _require(len(samples) == sample_count,
             f"{case['setting']} requires {sample_count} measured samples")
    for sample in samples:
        _sample(sample, role_bytes)
    components = samples[0]["components"].keys()
    _require(all(sample["components"].keys() == components for sample in samples),
             f"Preparation components differ among samples for {case['setting']}")
    return {
        "value": case["value"],
        "p50": {key: median(sample[key] for sample in samples) for key in PHASES},
        "components": {key: median(sample["components"][key] for sample in samples)
                       for key in sorted(components)},
        "bytes_written": median(sum(role["bytes_written"] for role in sample["roles"].values())
                                for sample in samples),
        "roles": {role: _summarize_role(samples, role) for role in role_bytes},
    }


def summarize_report(report):
    """Return the comparison snapshot derived from the raw observations."""
    _require(report["schema"] == SCHEMA, "Unexpected Grade benchmark schema")
    _require(isinstance(report["environment"], dict) and bool(report["environment"]),
             "Missing benchmark environment")
    profile, trees = report["profile"], report["trees"]
    sample_count = profile["samples"]
    edits = profile["edits"]
    _require(type(sample_count) is int and sample_count == 5 and bool(edits)
             and set(profile["reference"]) == edits.keys(),
             "Benchmark requires five samples and a reference value for every setting")
    _require(set(trees) == set(TREE_TYPES), "Benchmark requires Shader and Compositor trees")
    summary = {"schema": SCHEMA, "environment": report["environment"],
               "profile": profile, "trees": {}}
    for key in ("run_id", "extension_sha256"):
        if key in report:
            summary[key] = report[key]
    for tree_type, tree in trees.items():
        _require(tree["tree_type"] == tree_type and tree["reference"] == profile["reference"],
                 f"{tree_type} does not match the benchmark workload")
        role_bytes = _inventory(tree)
        bank_bytes = sum(role_bytes[role] for role in ("parameter", "web", "web_toe", "adaptance"))
        cases = {case["setting"]: case for case in tree["cases"]}
        _require(len(cases) == len(tree["cases"]) and edits == {
            setting: case["value"] for setting, case in cases.items()
        }, f"{tree_type} has missing, duplicate, or changed benchmark settings")
        summary["trees"][tree_type] = {
            "node_counts": tree["node_counts"],
            "node_total": tree["node_total"],
            "node_limit_exclusive": NODE_LIMIT_EXCLUSIVE,
            "node_budget_passed": tree["node_total"] < NODE_LIMIT_EXCLUSIVE,
            "images": tree["images"],
            "image_bytes": sum(image["bytes"] for image in tree["images"]),
            "bank_image_bytes": bank_bytes,
            "bank_image_limit_bytes": BANK_IMAGE_LIMIT_BYTES,
            "bank_image_budget_passed": bank_bytes < BANK_IMAGE_LIMIT_BYTES,
            "cases": {setting: _summarize_case(case, sample_count, role_bytes)
                      for setting, case in sorted(cases.items())},
        }
        if "node_components" in tree:
            summary["trees"][tree_type]["node_components"] = tree["node_components"]
    return summary


def _delta(current, previous):
    return {key: value - previous.get(key, 0) for key, value in current.items()} | {
        key: -value for key, value in previous.items() if key not in current
    }


def _case_delta(current, previous, timing_compatible):
    delta = {"bytes_written": current["bytes_written"] - previous["bytes_written"], "roles": {}}
    if timing_compatible:
        delta["p50"] = _delta(current["p50"], previous["p50"])
        delta["components"] = _delta(current["components"], previous["components"])
    for role in sorted(current["roles"].keys() & previous["roles"].keys()):
        values = current["roles"][role]
        old = previous["roles"][role]
        delta["roles"][role] = {
            key: None if value is None or old[key] is None else value - old[key]
            for key, value in values.items() if timing_compatible or not key.endswith("_seconds")
        }
    return delta


def _case_columns(case):
    """Share the metric names once across all settings of a baseline tree."""
    return ([("bytes_written",)]
            + [("p50", key) for key in PHASES]
            + [("components", key) for key in sorted(case["components"])]
            + [("roles", role, key) for role, values in case["roles"].items()
               for key in values])


def _baseline_snapshot(summary):
    baseline = dict(summary, trees={})
    for tree_type, tree in summary["trees"].items():
        cases = tree["cases"]
        columns = _case_columns(next(iter(cases.values())))
        rows = {}
        for setting, case in cases.items():
            _require(_case_columns(case) == columns, "Benchmark metrics vary across settings")
            row = []
            for column in columns:
                value = case
                for key in column:
                    value = value[key]
                row.append(value)
            rows[setting] = row
        baseline["trees"][tree_type] = {key: value for key, value in tree.items() if key != "cases"}
        baseline["trees"][tree_type].update(columns=columns, rows=rows)
    return baseline


def _baseline_case(tree, setting):
    case = {}
    for column, value in zip(tree["columns"], tree["rows"][setting], strict=True):
        destination = case
        for key in column[:-1]:
            destination = destination.setdefault(key, {})
        destination[column[-1]] = value
    return case


def _baseline_json(mapping, level=0):
    """Keep JSON objects indented and each compact measurement array on one line."""
    entries = []
    indent = "  " * level
    for key, value in mapping.items():
        encoded = (_baseline_json(value, level + 1) if isinstance(value, dict)
                   else json.dumps(value, separators=(",", ":"), allow_nan=False))
        entries.append(f"{indent}  {json.dumps(key)}: {encoded}")
    return "{\n" + ",\n".join(entries) + "\n" + indent + "}"


def compare_reports(report, baseline):
    """Compare compatible observations against a prior baseline snapshot."""
    current = summarize_report(report)
    return _compare(current, baseline)


def _compare(current, baseline):
    if not isinstance(baseline, dict) or current["schema"] != baseline.get("schema"):
        return {"compatible": False, "reasons": ["Benchmark schema differs"], "trees": {}}
    reasons = [f"Benchmark {key} differs" for key in ("environment", "profile")
               if current[key] != baseline.get(key)]
    try:
        deltas = {}
        for tree_type, tree in current["trees"].items():
            old = baseline["trees"][tree_type]
            current_images, old_images = _image_sizes(tree), _image_sizes(old)
            deltas[tree_type] = {
                "node_counts": _delta(tree["node_counts"], old["node_counts"]),
                "new_node_buckets": sorted(tree["node_counts"].keys() - old["node_counts"].keys()),
                "missing_node_buckets": sorted(old["node_counts"].keys() - tree["node_counts"].keys()),
                "node_components": _delta(tree.get("node_components", {}),
                                           old.get("node_components", {})),
                "new_node_components": sorted(tree.get("node_components", {}).keys()
                                               - old.get("node_components", {}).keys()),
                "missing_node_components": sorted(old.get("node_components", {}).keys()
                                                   - tree.get("node_components", {}).keys()),
                "node_total": tree["node_total"] - old["node_total"],
                "image_bytes": tree["image_bytes"] - old["image_bytes"],
                "image_bytes_by_bank": _delta(current_images, old_images),
                "new_images": sorted(current_images.keys() - old_images.keys()),
                "missing_images": sorted(old_images.keys() - current_images.keys()),
                "cases": {},
            }
            if current["profile"] == baseline.get("profile"):
                deltas[tree_type]["cases"] = {
                    setting: _case_delta(case, _baseline_case(old, setting), not reasons)
                    for setting, case in tree["cases"].items()
                }
    except (IndexError, KeyError, TypeError, ValueError):
        return {"compatible": False, "reasons": ["Invalid benchmark baseline"], "trees": {}}
    return {"compatible": not reasons, "reasons": reasons, "trees": deltas}


def _image_sizes(tree):
    return {f"{image['role']}:{image['bank']}": image["bytes"] for image in tree["images"]}


def _milliseconds(seconds):
    return "-" if seconds is None else f"{seconds * 1000:.3f}"


def _tree_markdown(tree_type, tree):
    yield from (
        f"## {tree_type}", "",
        f"Expanded node budget: {'PASS' if tree['node_budget_passed'] else 'FAIL'} "
        f"({tree['node_total']:,} / <{tree['node_limit_exclusive']:,}). "
        f"Mutable helper-bank budget: {'PASS' if tree['bank_image_budget_passed'] else 'FAIL'} "
        f"({tree['bank_image_bytes']:,} / <{tree['bank_image_limit_bytes']:,} bytes). "
        "The fixed output boundary and Adaptance inverse lookup are outside the mutable banks.", "",
        "| Node attribution | Count |",
        "|---|---:|",
        *(f"| {bucket} | {count:,} |" for bucket, count in tree["node_counts"].items()),
        f"| **Total** | **{tree['node_total']:,}** |", "",
    )
    if "node_components" in tree:
        yield from (
            "| Stage 3 Color detail | Count |",
            "|---|---:|",
            *(f"| {component} | {count:,} |"
              for component, count in tree["node_components"].items()),
            f"| **Stage 3 Color total** | **{tree['node_counts']['stage_3_color']:,}** |", "",
        )
    yield from (
        "| Helper image | Bank | Width x height | Format | Bytes |",
        "|---|---:|---:|---|---:|",
    )
    for image in tree["images"]:
        bank = "-" if image["bank"] is None else image["bank"]
        yield (f"| {image['role']} | {bank} | {image['width']} x {image['height']} | "
               f"{image['format']} | {image['bytes']:,} |")
    yield from (
        f"| **Total** | | | | **{tree['image_bytes']:,}** |", "",
        "| Setting | Edit p50 (ms) | Preparation p50 (ms) | Publication p50 (ms) | "
        "Total p50 (ms) | Bytes written p50 |",
        "|---|---:|---:|---:|---:|---:|",
    )
    for setting, case in tree["cases"].items():
        phases = " | ".join(_milliseconds(case["p50"][key]) for key in PHASES)
        yield f"| {setting} | {phases} | {case['bytes_written']:,} |"
    yield from (
        "",
        "| Setting | Helper image | Preparation p50 (ms) | Prepared samples | "
        "Write p50 (ms) | Pack p50 (ms) | Bytes written p50 | Changed samples | "
        "Reused samples | Replaced samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    )
    for setting, case in tree["cases"].items():
        for role, metrics in case["roles"].items():
            yield (
                f"| {setting} | {role} | {_milliseconds(metrics['preparation_seconds'])} | "
                f"{metrics['preparation_samples']} | {_milliseconds(metrics['write_seconds'])} | "
                f"{_milliseconds(metrics['pack_seconds'])} | {metrics['bytes_written']:,} | "
                f"{metrics['changed_samples']} | {metrics['reused_samples']} | "
                f"{metrics['replaced_samples']} |"
            )
    yield ""


def _comparison_markdown(comparison):
    yield from ("## Baseline comparison", "")
    for reason in comparison["reasons"]:
        yield "- " + reason
    if not comparison["trees"]:
        return
    if comparison["reasons"]:
        yield ""
    yield from (
        "| Tree | Node count change | Helper image bytes change |",
        "|---|---:|---:|",
        *(f"| {tree_type} | {tree['node_total']:+,} | {tree['image_bytes']:+,} |"
          for tree_type, tree in comparison["trees"].items()),
        "",
        "| Tree | Node bucket or helper image | Count or byte change |",
        "|---|---|---:|",
    )
    for tree_type, tree in comparison["trees"].items():
        for kind, deltas, new, missing in (
            ("nodes", tree["node_counts"], tree["new_node_buckets"], tree["missing_node_buckets"]),
            ("Stage 3 Color nodes", tree["node_components"], tree["new_node_components"],
             tree["missing_node_components"]),
            ("bytes", tree["image_bytes_by_bank"], tree["new_images"], tree["missing_images"]),
        ):
            for name, delta in deltas.items():
                state = " (added)" if name in new else " (removed)" if name in missing else ""
                if delta or state:
                    yield f"| {tree_type} | {name}{state} | {delta:+,} {kind} |"
    role_changes = []
    metrics = ("writes", "bytes_written", "changed_samples", "reused_samples", "replaced_samples")
    for tree_type, tree in comparison["trees"].items():
        for setting, case in tree["cases"].items():
            for role, values in case["roles"].items():
                if any(values[key] for key in metrics):
                    changes = " | ".join(f"{values[key]:+,}" for key in metrics)
                    role_changes.append(f"| {tree_type} | {setting} | {role} | {changes} |")
    if role_changes:
        yield from (
            "", "| Tree | Setting | Helper role | Writes p50 change | Bytes written p50 change | "
            "Changed samples delta | Reused samples delta | Replaced samples delta |",
            "|---|---|---|---:|---:|---:|---:|---:|", *role_changes,
        )
    if not comparison["compatible"]:
        return
    yield from (
        "",
        "| Tree | Setting | Total p50 change (ms) | Bytes written p50 change |",
        "|---|---|---:|---:|",
    )
    for tree_type, tree in comparison["trees"].items():
        for setting, case in tree["cases"].items():
            yield (f"| {tree_type} | {setting} | {case['p50']['total_seconds'] * 1000:+.3f} | "
                   f"{case['bytes_written']:+,} |")


def write_report(output_dir, report, baseline=None):
    """Write detailed observations, a Markdown summary, and a reusable baseline."""
    snapshot = summarize_report(report)
    result = dict(report, summary=snapshot["trees"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Installed Grade tree benchmark", "",
        f"{snapshot['profile']['samples']} measured edits per setting and tree. Total p50 "
        "uses the directly measured edit-to-publication intervals. Timings exclude scheduler "
        "waits and preview evaluation. Helper bytes measure raw RGBA32F pixels.",
        "",
        "Changed samples compare the candidate payload to the previous active payload. "
        "Reused samples retain the image ID and require zero writes. Replaced samples "
        "record an image ID change.", "",
    ]
    for tree_type, tree in snapshot["trees"].items():
        lines.extend(_tree_markdown(tree_type, tree))
    if baseline is not None:
        result["comparison"] = _compare(snapshot, baseline)
        lines.extend(_comparison_markdown(result["comparison"]))
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf8")
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8",
    )
    (output / "baseline.json").write_text(
        _baseline_json(_baseline_snapshot(snapshot)) + "\n",
        encoding="utf8",
    )
    return result
