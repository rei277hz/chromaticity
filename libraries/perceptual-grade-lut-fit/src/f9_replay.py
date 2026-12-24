"""Cross-score frozen F9 fits and check their specialized forward and inverse graphs."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import alt_order_report as paired, alt_order_run as run, balance_replay, chart_fit
from . import f9_checks, f9_fit, f9_model as model, f9_search, linear, optimizer, warp_replay, xyz


def _prefix(fit, reset):
    """The 64-start sequence retains the original 32 start IDs, including all wide draws."""
    losses = {r["start"]: r["loss"] for r in fit["starts"]}
    if not np.all(np.isfinite(list(losses.values()))) or min(losses.values()) < 0.:
        raise ValueError("Invalid F9 start loss")
    best = min(losses.values())
    start = fit["start"]
    if start is None:
        expected = reset
    elif losses.get(start) == best:
        expected = best
    else:
        raise ValueError("Wrong F9 winning start")
    if not (np.isclose(fit["loss"], expected, rtol=1.e-6, atol=1.e-9)
            and np.isclose(expected, min(best, reset), rtol=1.e-6, atol=1.e-9)):
        raise ValueError("Unmatched F9 winner loss")
    return min(reset, *(losses[i] for i in range(f9_fit.BUDGET["short"][0])))


def _grades(args, source):
    grades = {}
    for path, mode, profile in args.input:
        grade = Path(path)
        pixels, _, keep, weights, _ = run.inputs(source, grade, mode, Path(profile))
        target = chart_fit.target_coordinates(pixels[keep], mode)
        grades[grade.stem] = (mode, target, keep, weights)
    if (source.size != 256 or len(args.input) != 9 or len(grades) != 9
            or sum(mode == "aces" for mode, *_ in grades.values()) != 7):
        raise ValueError("Expected two open and seven display grades on the 256 chart")
    return grades


def replay(args, entries, folders, phase, validate=False):
    """Replay each matched trial independently. Shortlisting never reads validation data."""
    if phase not in ("short", "final") or validate and phase != "final":
        raise ValueError("Only the final F9 comparison may use the independent chart")
    if validate and any(getattr(args, k, None) is None
                        for k in ("validation", "validation_grades", "validation_profile")):
        raise ValueError("Independent replay requires the 512 chart, grade directory and weight profile")
    if not entries or len({entry["code"] for entry in entries}) != len(entries):
        raise ValueError("Expected distinct F9 replay codes")
    source = xyz.load_chart(args.chart)
    grades = _grades(args, source)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    targets, costs = {}, {}
    for entry, folder in zip(entries, folders, strict=True):
        code = entry["code"]
        design = model.Design.read(entry["design"])
        data, units = {}, []
        reset = {}
        for name, (mode, target, keep, weights) in grades.items():
            trial = f9_search.read_trial(folder, name, mode, entry["design"], f9_fit.BUDGET[phase], source.digest)
            if mode not in reset:
                reset[mode] = np.asarray(model.render(design.reset, scene, mode=mode, design=design)[1])
            train = ~source.holdout & keep
            error = (reset[mode][keep] - target)[~source.holdout[keep]]
            for k in run.OBJECTIVES:
                fit = trial["winners"][k]
                if np.shape(fit["unit"]) != design.origin.shape:
                    raise ValueError(f"Wrong F9 settings width for {code} / {name} / {k}")
                fit["hits"] = model.hits(design, fit["unit"], mode)
                fit["prefix_loss"] = _prefix(fit, optimizer.replay_loss(error, weights[k][train]))
                units.append(fit["unit"])
            data[name] = trial, target, keep, weights

        result = paired.replay(
            args if validate else SimpleNamespace(validation=None), source, design,
            {"fixed": True, "ratios": [1.] * len(units)}, units, data,
            backend=model.backend(design), physical=model.physical, region_stats=warp_replay.region_stats,
            screens=f9_checks.screen if phase == "final" else lambda *_: {})
        for name, grade in result["targets"].items():
            fits = grade.pop("values")
            for fit in fits.values():
                fit.pop("pre_placement_loss", None)
            if name not in targets:
                targets[name] = {**grade, "orders": {}}
            elif any(targets[name][k] != value for k, value in grade.items()):
                raise ValueError(f"Unmatched grade metadata for {name}")
            targets[name]["orders"][code] = fits
        costs[code] = balance_replay.cost(design, backend=model)
    return targets, costs
