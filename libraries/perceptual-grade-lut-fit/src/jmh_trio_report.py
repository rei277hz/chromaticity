"""Build the offline numerical report and the exact sampled control explorer."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import numpy as np
from . import jmh_controls as mc, jmh_trio as trio, jmh_trio_study as study


CONTROLS = trio.AXES
STEPS = 8


def _axis(lo, hi, value, targets):
    """Include the original, reset, matched edits and limits, densifying sparse regions."""
    points = [value]
    for x in [0., *targets, lo, hi]:
        if all(abs(x - y) > 1.e-9 for y in points):
            points.append(x)
    points.sort()
    while len(points) < STEPS:
        gaps = [(b - a, (a + b) / 2.) for a, b in zip(points, points[1:]) if lo <= a and b <= hi]
        if not gaps or max(gaps)[0] < 1.e-7:
            break
        points.append(max(gaps)[1])
        points.sort()
    return points


def _encode_state(info, controls, links):
    x, y, _, slopes = trio.curve(info, controls)
    return [links, controls.get(trio.LEVEL, 0.), trio.black_endpoint(info, controls),
            trio.pivot(info, controls), x.tolist(), y.tolist(), slopes.tolist()]


def grid(info, row):
    """Store exact curve coefficients and valid edges, never interpolate across infeasible states."""
    controls = row["controls"]
    start = trio.encode(info, controls)
    steps = []
    for edit in row["edits"]:
        index = CONTROLS.index(edit["control"])
        target = trio.encode(info, edit["controls"])
        if any(abs(a - b) > 1.e-8 for i, (a, b) in enumerate(zip(start, target, strict=True)) if i != index):
            raise ValueError(f"Matched edit of {edit['control']} moved a neighboring slider for {info} "
                             f"from {start} to {target}")
        steps.append((index, target[index], edit["direction"] * edit["size"]))
    limits = trio.bounds(info, controls)
    axes = [_axis(*limit, start[i], [v for k, v, _ in steps if i == k]) for i, limit in enumerate(limits)]

    def nearest(i, target):
        return min(range(len(axes[i])), key=lambda j: abs(axes[i][j] - target))

    initial = [nearest(i, a) for i, a in enumerate(start)]
    zero = [nearest(i, 0.) for i in range(3)]
    states, physical = [], {}
    for point in product(*(range(len(axis)) for axis in axes)):
        coords = tuple(axis[j] for axis, j in zip(axes, point, strict=True))
        try:
            values = trio.decode(info, controls, coords, check_path=False)
        except ValueError:
            states.append(None)
            continue
        physical[point] = values
        # Bit i connects this point to its predecessor on axis i.
        links = 0
        for i in range(3):
            before = list(point)
            before[i] -= 1
            previous = physical.get(tuple(before))
            if previous is None:
                continue
            try:
                trio.decode(info, previous, coords, check_path=True)
            except ValueError:
                continue
            links |= 1 << i
        states.append(_encode_state(info, values, links))

    if tuple(initial) not in physical:
        raise ValueError("Cannot reproduce starting look")
    edits = {}
    for i, target, step in steps:
        point = initial.copy()
        point[i] = nearest(i, target)
        if tuple(point) not in physical:
            raise ValueError("Matched edit is outside the legal shadow domain")
        edits[f"{CONTROLS[i]}{step}"] = point
    return dict(axes=axes, initial=initial, zero=zero if tuple(zero) in physical else None, states=states, edits=edits,
                errors=row["errors"])


def _pct(v):
    return f"{v:.2%}"


def locked_pair(gram, drop):
    """Keep both Midtones neighbors when projecting out the remaining shadow slider."""
    keep = [i for i in range(5) if i != drop]
    measured = study.response(np.asarray(gram)[np.ix_(keep, keep)])
    return dict(overlap=measured["overlap"][0], unique=measured["unique"][:2])


def locked_table(data):
    result = [["Design", "Fixed at original", "Free pair", "Split", "Mean overlap", "Peak overlap",
               "Peak look", "First mean energy", "Second mean energy", "Min energy"]]
    for key, model in data["census"]["models"].items():
        names = ["Black", "Brightness", "Toe" if key == "baseline" else "Contrast"]
        for drop in (2, 1, 0):
            pair = " / ".join(name for i, name in enumerate(names) if i != drop)
            for split in model["checks"]:
                rows = {look: locked_pair(parts[split]["all"]["gram"], drop) for look, parts in model["looks"].items()}
                worst = max(rows, key=lambda k: rows[k]["overlap"])
                response = np.array([r["unique"] for r in rows.values()])
                overlap = [r["overlap"] for r in rows.values()]
                result.append([data["models"][key]["label"], names[drop], pair, split.title(),
                               _pct(np.mean(overlap)), _pct(max(overlap)), worst,
                               *map(_pct, response.mean(axis=0)), _pct(response.min())])
    return result


def tables(data):
    rows = [["Design", "Result", "Mean overlap", "Peak overlap", "Mean unique", "Min unique",
             "Spill EV", "Black spill ΔJ/J", "Uncompensated ΔJ/J", "Unmatched", "Wrong", "Weak", "Progression failures"]]
    checks = [["Design", "Split", "Mean overlap", "Peak overlap", "Mean unique", "Min unique"]]
    census = [checks[0] + ["Peak contribution", "Failures"]]
    fit_header = ["Design", "Mean holdout Δ", "Worst Δ", "Grade hits + blocked", "Output hits"]
    refits = [fit_header]
    short = [fit_header + ["Mean overlap", "Peak overlap", "Mean unique", "Min unique"]]

    def independence(row):
        return [_pct(row[k]) for k in ("mean_overlap", "max_overlap", "mean_unique", "min_unique")]

    def fit(name, row):
        return [name, f'{row["mean"]:+.2f}%', f'{row["worst"]:+.2f}%', row["pressure"], row["output_hits"]]

    for key in data["order"]:
        model = data["models"][key]
        s = model["summary"]
        result = "Reference" if key == "baseline" else "Passed" if key in data["passing"] else "Excluded"
        rows.append([model["label"], result, *independence(s),
                     f'{s["spill"]:.5f}', f'{s["black_leak"]:.4f}', f'{s["raw_leak"]:.4f}',
                     *[s[k] for k in ("blocked", "wrong", "weak", "progression")]])
        for split, values in model["checks"].items():
            checks.append([model["label"], split.title(), *independence(values)])
        if model.get("fit"):
            refits.append(fit(model["label"], model["fit"]))
    for key, row in data["screen"].items():
        short.append(fit(key, row["fit"]) + independence(row["summary"]))
    result = dict(screen=rows, independence_by_split=checks)
    if data["frozen"]:
        frozen = [["Look", "Maximum control error", "Relative pixel change", "Relative inverse error"]]
        for look, row in data["frozen"].items():
            frozen.append([look, *[f"{row[k]:.4g}" for k in ("controls", "pixels", "inverse")]])
        result["frozen_look_replay"] = frozen
    if data["ideal"]:
        ideal = [["Look", "Black", "Brightness", "Contrast", "Black ceiling", "Brightness ceiling", "Contrast ceiling"]]
        for look, values in data["ideal"].items():
            ideal.append([look, *map(_pct, values["unique"]), *map(_pct, values["ceiling"])])
        result["independent_energy_with_separate_per_look_compensation"] = ideal
    if data.get("brackets"):
        edits = [["Design", "Pair", "Matched", "Mean overlap", "Peak overlap", "Peak look", "Peak edit"]]
        for key, looks in data["brackets"].items():
            for i, pair in enumerate(("Black / Brightness", "Black / Contrast", "Brightness / Contrast")):
                if key == "baseline":
                    pair = pair.replace("Contrast", "Toe")
                samples = [(row[i], name, step) for name, matches in looks.items()
                           for step, row in enumerate(matches) if row[i] is not None]
                if samples:
                    peak, name, step = max(samples)
                    detail = [_pct(sum(x[0] for x in samples) / len(samples)), _pct(peak), name,
                              ("− Small", "− Large", "+ Small", "+ Large")[step]]
                else:
                    detail = ["—"] * 4
                edits.append([data["models"][key]["label"], pair, len(samples), *detail])
        result["measured_edits_on_validation"] = edits
    for key, model in data["census"]["models"].items():
        for split, values in model["checks"].items():
            peak = values["max_pixel_fraction"]
            census.append([data["models"][key]["label"], split.title(), *independence(values),
                           _pct(peak) if peak is not None else "—", ", ".join(values["failures"]) or "—"])
    result["all_weighted_colors"] = census
    if "brackets" in data:
        result["locking_one_slider"] = locked_table(data)
    if len(short) > 1:
        result["short_refits"] = short
    if len(refits) > 1:
        result["full_refits"] = refits
    replay = data["replay"]
    if replay:
        replayed = [["Curve", "Holdout", "Validation", "Uniform validation", "Signed part", "Nonnegative part",
                     "Float64 worst", "Float32 photo p99.9", "Float32 worst"]]
        for design, errors in replay["inverse"].items():
            holdout = replay["totals"]["holdout"]["balanced"]["double"][design]
            validation = replay["totals"]["validation"]["balanced"]
            uniform = data["accuracy"][design]["both"]["uniform_validation"]["mix"]
            replayed.append([design, f"{holdout:.8f}", f'{validation["double"][design]:.8f}', f"{uniform:.8f}",
                             *[f"{validation[k][design]:.8f}" for k in ("signed", "nonnegative")],
                             f'{replay["inverse64"][design]["maximum"]:.4g}',
                             f'{errors["photo_p999"]:.4g}', f'{errors["maximum"]:.4g}'])
        result["independent_replay"] = replayed
    if data["geometry"]:
        shapes = [["Curve", "Look", "Minimum slope", "Maximum slope", "Peak curvature below Midtones"]]
        for design, geometry in data["geometry"].items():
            for look, record in geometry.items():
                shapes.append([design, look, *[f"{record[k]:.4g}" for k in
                               ("minimum_slope", "maximum_slope", "low_peak_curvature")]])
        result["tone_geometry"] = shapes
    return result


def summary(data):
    text = ["# PG 0.1 JMh · Unified shadow controls", "", data["verdict"], "",
            "Use `index.html` to inspect the reference and selected candidates, their slider limits, "
            "post-Black curves and matched photographs.", "",
            "The largest pairwise overlap must average at most 80%, with no look above 90%. "
            "The weakest independent energy must average at least 15%, with no look below 5%. "
            "The mean includes the nine fits, reset and a mixed grade.", ""]
    for key in data["preview"]:
        m = data["models"][key]
        outcome = "Reference" if key == "baseline" else ", ".join(m["failures"]) or "Passed"
        text.append(f'- **{m["label"]}** · {outcome}')
    for name, rows in data["tables"].items():
        text.extend(["", "## " + name.replace("_", " ").capitalize(), ""])
        if name == "locking_one_slider":
            text.extend(["Each look keeps its original value for the fixed slider. The other two retain their "
                         "original edit paths. These local measurements over all weighted colors cannot predict "
                         "fit quality after replacing the fixed setting with one shared rule.", ""])
        for i, row in enumerate(rows):
            text.append("| " + " | ".join(str(v).replace("|", r"\|") for v in row) + " |")
            if i == 0:
                text.append("|" + "---|" * len(row))
    return "\n".join(text) + "\n"


def copy_examples(root, out, entries, previews):
    """Use only images from the same decision, copying each source once."""
    dest = out / "examples"
    dest.mkdir(exist_ok=True)
    saved, seen, result = {}, set(), []
    for entry in entries:
        key, look = entry["key"], entry["look"]
        name = entry["control"] + str(entry["direction"] * entry["size"])
        case = key, look, name
        if case in seen or name not in previews[key][look]["edits"]:
            raise ValueError("Unmatched example photograph")
        seen.add(case)
        item = dict(entry)
        for role in ("original", "edited"):
            src = (root / entry[role]).resolve()
            if not src.is_relative_to(root.resolve()) or src.suffix.lower() != ".jpg":
                raise ValueError("Expected a local JPEG")
            if src not in saved:
                saved[src] = f"examples/{len(saved):04d}.jpg"
                copyfile(src, out / saved[src])
            item[role] = saved[src]
        result.append(item)
    return result


def build(decision, census, examples, template, out):
    data = json.loads(decision)
    photos = json.loads((examples / "examples.json").read_bytes())
    if photos["decision_sha256"] != sha256(decision).hexdigest() or census["decision_sha256"] != photos["decision_sha256"]:
        raise ValueError("Census, examples and decision differ")
    passing, preview, models = data["passing"], data["preview"], data["models"]
    if ("baseline" not in preview or len(set(preview)) != len(preview) or set(preview) != census["models"].keys()
            or any(models[k]["failures"] or k == "baseline" for k in passing)):
        raise ValueError("Inconsistent preview or decision")
    data["census"] = census
    data["order"] = list(dict.fromkeys([*passing, *preview, *models]))
    data["verdict"] = ("Selected " + models[passing[0]]["label"]) if passing else "No design met all requirements."
    data["tables"] = tables(data)
    plots = {k: {look: grid(models[k]["info"], row) for look, row in models[k]["looks"].items()} for k in preview}
    out.mkdir(exist_ok=True, parents=True)
    data["examples"] = copy_examples(examples, out, photos["examples"], plots)
    data["decision_sha256"] = photos["decision_sha256"]
    (out / "summary.md").write_text(summary(data))
    (out / "report.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    # The browser uses only coefficients, results and example paths. Keep optimizer inputs out of the page.
    ui = {k: data[k] for k in ("verdict", "passing", "preview", "order", "examples", "tables")}
    ui["designs"] = len((set(data["models"]) | set(data["screen"])) - {"baseline"})
    ui["calibration"] = {k: mc._CAL[k] for k in ("fl", "gamma", "white_response")}
    ui["labels"] = {k: models[k]["label"] for k in models}
    ui["summary"] = {k: models[k]["summary"] for k in models}
    ui["failures"] = {k: models[k]["failures"] for k in models}
    ui["stats"] = {
        "samples": {k: {look: row["measurements"] for look, row in models[k]["looks"].items()} for k in preview},
        "census": {k: census["models"][k]["looks"] for k in preview},
    }
    ui["plots"] = plots
    serialized = json.dumps(ui, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("__REPORT__", serialized))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("decision", "census", "examples", "template", "output-dir"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    build(args.decision.read_bytes(), json.loads(args.census.read_bytes()), args.examples,
          args.template.read_text(), args.output_dir)
