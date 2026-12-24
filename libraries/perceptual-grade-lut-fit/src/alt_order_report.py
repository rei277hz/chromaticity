"""Learn continuous constants per order, cross-score both objectives and replay the frozen finalists."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_interleave as model, alt_order_knots as laws, alt_order_place as placement
from . import alt_order_run as run, alt_order_summary as report, chart_fit, chart_weights
from . import control_toning, linear, optimizer, xyz


def statistics(error, keep, photo, half):
    ids = np.flatnonzero(keep & half)
    residual = error[ids]
    result = {"photo": optimizer.statistics(residual, photo[ids]),
              "uniform": optimizer.statistics(residual)}
    for record in result.values():
        record["worst_vertex"] = int(ids[record["worst_vertex"]])
    return result


def _layout(d):
    values = d.locations
    return {"tone_ev": np.log2(control_toning.nits(values[:2]) / 203.).tolist(),
            "toning_ev": np.log2(control_toning.nits(values[2:5]) / 203.).tolist(),
            "shadow_transition": values[5], "black_endpoint": values[6],
            "tone_peak_nits": float(control_toning.nits(values[7])), "toning_highlights": values[8],
            "black_fraction": values[9], "black_negative_fraction": values[10],
            "shares": dict(zip(d.splits, values[11:], strict=True))}


def prepare(args, source, d):
    rows, entries = [], {}
    for grade, mode, profile in args.input:
        grade = Path(grade)
        trial = run.read(args.trials / (grade.stem + ".json"))
        if (trial["design"] != d.fields() or trial["grade"] != grade.stem or trial["mode"] != mode
                or set(trial["winners"]) != set(run.OBJECTIVES)):
            raise ValueError("Mismatched order and grade")
        target, _, keep, weights, data = run.inputs(source, grade, mode, Path(profile))
        for k in run.OBJECTIVES:
            value = trial["winners"][k]
            rows.append((mode, value["unit"], data[k], value["loss"]))
        entries[grade.stem] = (trial, chart_fit.target_coordinates(target[keep], mode), keep, weights)
    if len(entries) != 9:
        raise ValueError("Every order requires all nine grades")
    return rows, entries


def score(args):
    source = xyz.load_chart(args.chart)
    selection = run.read(args.selection)
    code = selection["next"][args.batch]
    refined = args.validation is not None
    initial = model.Design(code, tuple(selection["locations"][code]) if refined else None)
    rows, entries = prepare(args, source, initial)
    # Placement has no access to holdout scores or the validation chart.
    if refined:
        design = initial
        units = [r[1] for r in rows]
        placement_info = selection["placement"][code]
    else:
        placement_info = placement.place(code, rows)
        units = placement_info.pop("units")
        design = model.Design(code, tuple(placement_info["locations"]))
    result = replay(args, source, design, placement_info, units, entries)
    result["layout"] = _layout(design)
    return result


def replay(args, source, design, placement_info, units, entries, *, backend=model, screens=model.screen,
           physical=None, curves=None, region_stats=None, compare=None):
    """Score fixed settings across both training distributions, with optional independent replay."""
    code = design.key
    refined = args.validation is not None
    result = {"design": design.fields(), "placement": placement_info, "chart": source.digest, "targets": {}}
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    frozen = {}
    for i, (grade, (trial, target, keep, weights)) in enumerate(entries.items()):
        mode = trial["mode"]
        outcomes = {}
        for j, k in enumerate(run.OBJECTIVES):
            unit = np.array(units[2 * i + j])
            win = trial["winners"][k]
            if not np.all((unit >= 0.) & (unit <= 1.)) or not backend.PARENT.certified(backend.PARENT.warp_values(unit)):
                raise ValueError(f"Invalid fitted coordinates {code} / {grade} / {k}")
            theta = backend.decode(unit, design.mask(mode), design)
            frozen[grade, k] = theta
            _, coords = backend.render(theta, scene, mode=mode, design=design)
            error = np.zeros_like(scene)
            error[keep] = np.asarray(coords)[keep] - target
            if not np.isfinite(error).all():
                raise FloatingPointError(f"Nonfinite {code} replay on {grade}")
            checks = screens(design, theta, scene[keep], mode, weights[k][keep])
            splits = {label: statistics(error, keep, weights["photo"], half)
                      for label, half in zip(("fit", "holdout"), source.halves(), strict=True)}
            ratio = 1. if refined else placement_info["ratios"][2 * i + j]
            if not np.isclose(splits["fit"][k]["loss"], win["loss"] * ratio, atol=1.e-9, rtol=1.e-6):
                raise ValueError(f"Unmatched training score {code} / {grade} / {k}")
            effective = (laws.settings(theta, laws.knots(design.locations)) if physical is None
                         else physical(theta, design))
            active = design.mask(mode)
            settings = {name: float(effective[index]) for index, name in enumerate(design.names()) if active[index]}
            outcomes[k] = {**win, **splits, "loss": splits["fit"][k]["loss"],
                           **({} if refined else {"pre_placement_loss": win["loss"]}),
                           "settings": settings, "unit": unit.tolist(),
                           "passed": all(c["passed"] for c in checks.values()), "screens": checks}
            if curves is not None:
                outcomes[k]["curves"] = curves(design, theta)
            if compare is not None:
                compare(grade, k, mode, source, scene, keep, weights["photo"], target, coords, validation=False)
        result["targets"][grade] = {"mode": mode, "values": outcomes}
    if refined:
        validate(args, result, design, frozen, backend=backend, region_stats=region_stats, compare=compare)
    return result


def validate(args, result, design, frozen, *, backend=model, region_stats=None, compare=None):
    source = xyz.load_chart(args.validation)
    if source.digest == result["chart"] or source.size != 512:
        raise ValueError("Expected an independent chart")
    photo, _ = chart_weights.load_profile(args.validation_profile, source)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    result["validation_chart"] = source.digest
    for name, row in result["targets"].items():
        grade = args.validation_grades / (name + ".exr")
        graded = xyz.read_image(grade, source.size)
        mode = row["mode"]
        keep = run.alt_dataset.rec709_mask(graded) if mode == "aces" else np.ones(len(graded), bool)
        weights = chart_weights._normalize(photo * keep, source)
        target = chart_fit.target_coordinates(graded[keep], mode)
        row.update(validation_retained=int(keep.sum()), validation_sha256=sha256(grade.read_bytes()).hexdigest())
        for k in run.OBJECTIVES:
            _, coords = backend.render(frozen[name, k], scene, mode=mode, design=design)
            error = np.zeros_like(scene)
            error[keep] = np.asarray(coords)[keep] - target
            row["values"][k]["validation"] = statistics(error, keep, weights, keep)
            if region_stats is not None:
                mass = weights if k == "photo" else keep
                row["values"][k]["validation_regions"] = region_stats(source, error, keep, mass)
            if compare is not None:
                compare(name, k, mode, source, scene, keep, weights, target, coords, validation=True)


def collect(rows, selection):
    codes = [row["design"]["order"] for row in rows]
    if (codes != selection["next"] or len({row["chart"] for row in rows}) != 1
            or len({row.get("validation_chart") for row in rows}) != 1):
        raise ValueError("Mismatched order selection or chart")
    refined = "validation_chart" in rows[0]
    targets = {}
    for name, entry in rows[0]["targets"].items():
        if any(r["targets"][name]["mode"] != entry["mode"] for r in rows):
            raise ValueError("Mismatched grading modes")
        targets[name] = {k: v for k, v in entry.items() if k != "values"}
        targets[name]["orders"] = {code: r["targets"][name]["values"] for code, r in zip(codes, rows, strict=True)}
    data = report.summarize(targets, codes, refined)
    data.update(chart=rows[0]["chart"], validation_chart=rows[0].get("validation_chart"),
                starts=run.REFINE_STARTS if refined else run.original.STARTS,
                max_iterations=run.REFINE_STEPS if refined else run.original.FULL_FIT["max_iterations"],
                locations={c: r["design"]["locations"] for c, r in zip(codes, rows, strict=True)},
                layout={c: r["layout"] for c, r in zip(codes, rows, strict=True)},
                placement={c: r["placement"] for c, r in zip(codes, rows, strict=True)})
    if refined and any(data["locations"][k] != selection["locations"][k] for k in codes):
        raise ValueError("Landmark drift during final fits")
    return data


def markdown(data):
    def pair(values):
        return ", ".join(f"{v:.3f}" for v in values)
    lines = [report.markdown(data), "## Continuous landmarks by order", "",
             "Tone and Toning EV are relative to 203 nits. Transition, Black fade and Toning peak use J_A. "
             "Both Black joins are fractions of the fade distance on their own side of zero. "
             "Split shares give the fraction at the first pass. The second uses the remainder.", "",
             "| Order | Tone EV | Toning EV | Transition | Black fade | + Join | − Join | Tone peak nits | Toning peak | Shares |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in data["ranking"]:
        code = row["code"]
        v = data["layout"][code]
        fractions = ", ".join(f"{k} {x:.3f}" for k, x in v["shares"].items())
        lines.append(f'| `{code}` | {pair(v["tone_ev"])} | {pair(v["toning_ev"])} | {v["shadow_transition"]:.3f} '
                     f'| {v["black_endpoint"]:.3f} | {v["black_fraction"]:.3f} | {v["black_negative_fraction"]:.3f} '
                     f'| {v["tone_peak_nits"]:.2f} '
                     f'| {v["toning_highlights"]:.3f} | {fractions} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "selection", "validation", "validation-grades", "validation-profile", "trials", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=arg in ("selection", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--result", type=Path, action="append")
    args = parser.parse_args()
    if args.result:
        data = collect([run.read(p) for p in args.result], run.read(args.selection))
        run.save(args.output_dir, data, "report.json")
        run.save(args.output_dir, {k: data[k] for k in ("next", "locations", "placement")}, "selection.json")
        (args.output_dir / "summary.md").write_text(markdown(data))
    else:
        run.pin(args.batch, 16 if args.validation else 32)
        run.save(args.output_dir, score(args))


if __name__ == "__main__":
    main()
