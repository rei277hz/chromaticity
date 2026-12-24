"""Assemble the comparison and rank model changes at equal weight per grade."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from . import alt_dataset, alt_html, alt_model as model, alt_orders, alt_place, alt_select as select
from . import control_report, control_scores as scores, control_slope, full_search


def describe(d, phase):
    entries = [law.OPTIONS[k] for law, options in d.laws.values() for k in options]
    if d.order != model.DEFAULT_ORDER:
        names = {"W": "Warp", "H": "Hue", "D": "Density", "X": "Hue + Density", "E": "Exposure",
                 "T": "Tone + Follow", "B": "Black Level", "N": "Toning", "A": "Appearance",
                 "S": "Saturation", "C": "Compression"}
        path = " → ".join(["Linear", *(names[token] for token in d.order), "Output (display only)"])
        entries.insert(0, ("order", "Order " + d.order, path + "."))
    return {**d.fields(), "phase": phase, "diagnostic": select.diagnostic(d),
            "label": " + ".join(row[1] for row in entries) or "Reference",
            "description": " ".join(row[2] for row in entries) or
            "Original six hues, H–K Tone, Squared Follow, Strength up to 8 and a fixed 65 J_A transition."}


def choose(ranking, designs):
    eligible = [r for r in ranking if r["eligible"]]
    if not eligible:
        raise ValueError("No eligible design, inspect numerical screens before recommending controls")
    limit = (1. + select.BAND) * (100. + eligible[0]["mean_change_pct"]["holdout"])
    for r in ranking:
        r["in_band"] = r["eligible"] and 100. + r["mean_change_pct"]["holdout"] <= limit
    chosen = min((r for r in eligible if r["in_band"]),
                 key=lambda r: (select.simplicity(designs[r["design"]]), r["mean_change_pct"]["holdout"], r["design"]))
    return {"best": ranking[0]["design"], "best_eligible": eligible[0]["design"], "recommended": chosen["design"]}


def summarize(data, designs):
    targets = data["targets"]
    refined = "refine" in data["selection"]
    starts, fit = ((model.REFINE_STARTS, model.REFINE) if refined else (model.STARTS, model.FULL_FIT))
    data.update(study="control-alternatives", metric="Photo-weighted squared modCAM16 UCS ΔE",
                baseline=model.BASELINE.key, stages=model.STAGES,
                search={"starts": starts, "seed": full_search.SEED, **fit,
                        "simplification_band": select.BAND, "regression_limit_pct": scores.REGRESSION_PCT,
                        "fixed": {"linear": "full 3x3", "brightness": "sqrt(J_A^2 + 66 C)",
                                  "warp_degrees": model.prior.BASELINE.angles, "tone_ev": control_slope.TONE_EV,
                                  "toning_ev": control_slope.TONING_EV, "transition": 65., "strength_max": 8.,
                                  "follow": "squared", "first": "Linear", "last": "Output (display only)"}},
                contributions=scores.contributions(targets, model.BASELINE.key),
                ranking=scores.rank(targets, model, designs.values()))
    control_report.summarize_starts(data)
    display = {k for k, t in targets.items() if t["mode"] == "aces"}
    for row in data["ranking"]:
        key = row["design"]
        winners = {name: target["designs"][key]["winner"] for name, target in targets.items()}
        failures = {name: [s for s, screen in winner["screens"].items() if not screen["passed"]]
                    for name, winner in winners.items()}
        reasons = []
        if select.diagnostic(designs[key]):
            reasons.append("Hard clipping benchmark" if "hard-clip" in designs[key].ids else
                           "Changes H–K preservation" if any(k.startswith("compensation-") for k in designs[key].ids)
                           else "Additional per-grade controls")
        reasons.extend(f"{name} exceeds +5%" for name in row["regressions"])
        reasons.extend(f"{name} failed {', '.join(stages)}" for name, stages in failures.items() if stages)
        row.update(eligible=not reasons, reasons=reasons, cost=select.cost(designs[key]),
                   display_change_pct=float(np.mean([row["changes_pct"][name]["holdout"] for name in sorted(display)])),
                   mean_p95_delta_e=float(np.mean([w["holdout"]["p95_delta_e"] for w in winners.values()])),
                   guarded=[name for name, w in winners.items() if w["screens"]["tone"]["guarded"]])
    data.update(choose(data["ranking"], designs))
    data["stage_best"] = {}
    def changes(d):
        return tuple(d.laws) + (("order",) if d.order != model.DEFAULT_ORDER else ())

    for stage in (*model.STAGES, "order"):
        rows = [r for r in data["ranking"] if changes(designs[r["design"]]) == (stage,)]
        if rows:
            data["stage_best"][stage] = {"lowest": rows[0]["design"],
                                         "eligible": next((r["design"] for r in rows if r["eligible"]), None)}
    return data


def merge(data, batch):
    if data.setdefault("chart_sha256", batch["chart_sha256"]) != batch["chart_sha256"]:
        raise ValueError("Mismatched source across replays")
    for name, t in batch["targets"].items():
        dest = data["targets"].setdefault(name, t)
        if dest is t:
            continue
        if (any(dest.get(field) != t.get(field) for field in ("target_sha256", "mode", "weights", "filter", "coverage"))
                or t["designs"].keys() & dest["designs"].keys()):
            raise ValueError(f"Stale or repeated replay for {name}")
        for phase, usage in t["cpu_usage"].items():
            dest["cpu_usage"].setdefault(phase, []).extend(usage)
        dest["designs"].update(t["designs"])


def audit(data, designs, selections):
    targets = data["targets"]
    count = model.REFINE_STARTS if "refine" in selections else model.STARTS
    if len(targets) != 9 or alt_dataset.DIRECT not in targets or sum(t["mode"] == "aces" for t in targets.values()) != 7:
        raise ValueError("Expected two open and seven display targets")
    total = 0
    training = {}
    for name, t in targets.items():
        if (t["mode"] == "aces") != ("filter" in t):
            raise ValueError(f"Wrong display filter for {name}")
        if t["designs"].keys() != {d.key for d in designs.values() if select.applies(d, t["mode"])}:
            raise ValueError(f"Incomplete replay for {name}")
        for key, d in designs.items():
            if not select.applies(d, t["mode"]):
                t["designs"][key] = t["designs"][model.BASELINE.key]
                continue
            entry = t["designs"][key]
            starts = entry["starts"]
            w = entry["winner"]
            stages = [model.PARTS[k] for k in d.order]
            stages.insert(stages.index("tone") + 1, "follow")
            if t["mode"] == "aces":
                stages.append("output")
            if (not d.mask(t["mode"])[:9].all() or len(starts) != count or list(w["screens"]) != stages
                    or w["settings"]["shadow_slope_transition"] != 65.
                    or w["start"] != control_report.select(entry["reset"], starts)["start"]):
                raise ValueError(f"Invalid trial or replay for {name} / {key}")
            total += len(starts)
            training.setdefault(d, {})[name] = {"loss": w["fit"]["loss"], "start": w["start"],
                                               "reset_loss": entry["reset"]["fit"]["loss"]}
    for phase, selection in selections.items():
        if phase == "refine":
            if set(selections) != {"refine"} or len(designs) > select.FINALISTS:
                raise ValueError("Invalid refinement batch")
            continue
        if phase == "orders":
            chosen = alt_orders.shortlist(selection["orders"], selection["loss"], alt_orders.FINAL + 1)
            if (set(selection["grades"]) != targets.keys() or selection["screened"] != len(alt_orders.catalog())
                    or selection["next"] != [model.Design(order=s).fields() for s in chosen if s != model.DEFAULT_ORDER]):
                raise ValueError("Changed order selection")
            continue
        if phase == "shared":
            if alt_place.choose(selection["placements"]) != selection:
                raise ValueError("Shared placement shortlist changed")
            continue
        rows = selection["training"]
        subset = {}
        for key, info in rows.items():
            d = designs[key]
            subset[d] = info["grades"]
            if training[d].keys() != subset[d].keys():
                raise ValueError(f"Incomplete training shortlist for {key}")
            for name, selected in subset[d].items():
                replay = training[d][name]
                if (selected["start"] != replay["start"]
                        or not np.isclose(selected["reset_loss"], replay["reset_loss"], rtol=1.e-6, atol=1.e-9)
                        or not np.isclose(selected["loss"], replay["loss"], rtol=1.e-6, atol=1.e-9)):
                    raise ValueError(f"Training selection drifted for {name} / {key}")
        if selection != select.propose(phase, subset):
            raise ValueError(f"{phase} shortlist changed")
    data["fitted_starts"] = total


def copy_grade(source, destination):
    # Remote input directories are read-only. Keep the merged grade
    # directory writable and copy the shared display mask exactly once.
    destination.mkdir(parents=True, exist_ok=True)
    mask = source / "included.npy"
    saved = destination / mask.name
    if mask.exists():
        if saved.exists():
            if saved.read_bytes() != mask.read_bytes():
                raise ValueError(f"Inconsistent display mask for {source.name}")
        else:
            shutil.copyfile(mask, saved)
    for entry in source.iterdir():
        if entry != mask:
            shutil.copytree(entry, destination / entry.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--round", type=Path, action="append", required=True)
    parser.add_argument("--selection", nargs=2, action="append", required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    selections = {phase: json.loads(Path(path).read_text()) for phase, path in args.selection}
    data = {"targets": {}, "designs": {}, "selection": selections}
    designs = {}
    for path in args.round:
        batch = json.loads((path / "metrics.json").read_text())
        for key, fields in batch["designs"].items():
            d = model.Design.read(fields)
            if key in designs or key != d.key:
                raise ValueError(f"Repeated or mismatched design {key}")
            designs[key] = d
            data["designs"][key] = describe(d, batch["phase"])
        merge(data, batch)
        for name in batch["targets"]:
            copy_grade(path / name, output / name)
    phases = ("refine",) if "refine" in selections else select.PHASES
    expected = [d for phase in phases for d in select.designs(phase, selections.get(phase))]
    if set(designs.values()) != set(expected) or len(expected) != len(designs):
        raise ValueError("Study does not cover all proposed controls")
    audit(data, designs, selections)
    summarize(data, designs)
    with (output / "report.json").open("w") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)
    (output / "index.html").write_text(alt_html.explore(data), encoding="utf-8")


if __name__ == "__main__":
    main()
