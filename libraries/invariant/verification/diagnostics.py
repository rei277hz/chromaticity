"""Render proof failures for developers, including on failed remote actions."""

from contextlib import contextmanager

from .model import VerificationError


def position(location):
    if not location:
        return ""
    return "{file}:{line}:{column}".format(**location)


def location_for(requirements, name):
    locations = getattr(requirements, "locations", {})
    if name in locations:
        return locations[name]
    return locations.get(name.removeprefix("defined.").removeprefix("premise."))


@contextmanager
def checking(requirements, name, field=None):
    """Attach context to errors raised before a solver obligation exists."""
    try:
        yield
    except (VerificationError, SyntaxError) as error:
        label = name if field is None else name + "." + field
        origin = location_for(requirements, label) or location_for(requirements, name)
        prefix = position(origin) + " " if origin else ""
        raise VerificationError(f"{prefix}{label}: {error}") from error


def _brief(value, limit=320):
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _bindings(label, values):
    if not values:
        return []
    shown = [f"{key}={_brief(value)}" for key, value in list(values.items())[:8]]
    if len(values) > len(shown):
        shown.append(f"and {len(values) - len(shown)} more")
    return [f"  {label} " + ", ".join(shown)]


def _failure(item):
    name = item["name"]
    actual = item["actual"]
    category = item.get("category")
    if actual == "unknown":
        detail = "solver inconclusive: " + item.get("reason", "unknown")
    elif category == "nonvacuity":
        detail = "contradictory premises, no valid input satisfies the assumptions"
    elif category == "witness":
        detail = "unreachable witness, no single input satisfies all assertions"
    elif name.startswith("defined."):
        detail = "unsafe evaluation"
    else:
        detail = "counterexample"
    lines = [f"{name}: {detail} (expected {item['expected']}, got {actual})"]
    seen = set()
    for component in item.get("components", []):
        if component["actual"] == "unsat":
            continue
        reason = component.get("check") or component.get("expression")
        if component.get("expression"):
            reason = f"Assertion {component['index'] + 1}: {reason}"
        if reason and component["actual"] == "unknown" and actual != "unknown":
            reason += " (solver inconclusive: " + component.get("reason", "unknown") + ")"
        if reason and reason not in seen and len(seen) < 3:
            origin = position(component.get("location"))
            lines.append("  " + (origin + " " if origin else "") + _brief(reason))
            seen.add(reason)
    if item.get("expression") and not seen:
        lines.append("  " + _brief(item["expression"]))
    replay = item.get("replay")
    if replay and replay["ok"]:
        case = replay["cases"][0]
        message = "  Reproduced with the Python policy"
        failed = case.get("failed_assertions")
        if failed and item.get("components"):
            label = "assertion" if len(failed) == 1 else "assertions"
            message += f" ({label} " + ", ".join(str(index + 1) for index in failed) + ")"
        lines.append(message)
        lines.extend(_bindings("Inputs", case["inputs"]))
        lines.extend(_bindings("Values", case.get("values")))
    else:
        if replay:
            lines.append("  Replay failed: " + _brief(replay.get("reason", "no case")))
        lines.extend(_bindings("Solver model", item.get("counterexample")))
    return lines


def _mutation_failure(item):
    lines = ["mutation." + item["name"] + ": " + item.get("reason", "control failed")]
    detected = item.get("detected_by", [])
    missing = [name for name in item.get("detects", []) if name not in detected]
    if missing:
        lines.append("  Missing counterexamples for " + ", ".join(missing))
    if detected:
        lines.append("  Detected by " + ", ".join(detected))
    for check in item.get("obligations", []):
        if check["actual"] == "unknown" and (not missing or check["name"] in missing):
            lines.append(f"  {check['name']}: " + check.get("reason", "solver inconclusive"))
    if item.get("replay", {}).get("reason"):
        lines.append("  Replay failed: " + _brief(item["replay"]["reason"]))
    return lines


def format_failures(report):
    """Keep stderr bounded. Detailed models remain available in report.json."""
    failures = [item for item in report.get("obligations", []) if not item["ok"]]
    controls = [item for item in report.get("mutations", []) if not item["ok"]]
    lines = []
    if report.get("error"):
        lines.append(_brief(report["error"], 1500))
    for item in (failures + controls)[:8]:
        detail = _failure(item) if "expected" in item else _mutation_failure(item)
        # The first SAT component supplies the model, even when an earlier
        # assertion was inconclusive. Point the heading at that assertion.
        location = next((part["location"] for part in item.get("components", [])
                         if part.get("location") and part["actual"] == item["actual"]),
                        item.get("location"))
        origin = position(location)
        if origin:
            detail[0] = origin + " " + detail[0]
        lines.extend(detail)
    omitted = len(failures) + len(controls) - 8
    if omitted > 0:
        lines.append(f"{omitted} more failures omitted")
    text = "\n".join(lines)
    return text if len(text) <= 12000 else text[:12000] + "\nFurther details omitted"
