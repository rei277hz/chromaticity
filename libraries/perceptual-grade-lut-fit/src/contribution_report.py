"""Attribute the measured Kodak replay losses to Grade stages and control families."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

from . import contribution_model as model
from . import contribution_scores as scores
from . import full, full_search, optimizer, oracle, warp
from .cli import load_worker_profile
from .contribution_design import (
    Configuration, FAMILIES, STAGES, STARTS, configurations, experiments,
)


LOSS_TOL = 1e-8


def shapley(losses):
    """Credit is the expected loss reduction when a stage enters a random ordering."""
    n = len(losses).bit_length() - 1
    credit = []
    for i in range(n):
        bit = 1 << i
        credit.append(sum((losses[s] - losses[s | bit]) / (n * comb(n-1, s.bit_count()))
                          for s in range(1 << n) if not s & bit))
    return credit


def ranks(values):
    return {name: 1 + sum(other > value + LOSS_TOL for other in values.values())
            for name, value in values.items()}


def winners(records, omitted=None):
    return {key: min((row for row in starts if omitted is None or row["start"] != omitted),
                     key=lambda row: row["reference_loss"])
            for key, starts in records.items()}


def attribution(best, stages, knockouts):
    stage_losses = {bits: best[c.key]["reference_loss"] for bits, c in stages.items()}
    all_bits = len(stages) - 1
    reference = stage_losses[all_bits]
    shared = dict(zip(STAGES, shapley(stage_losses), strict=True))
    unique = {stage: stage_losses[all_bits ^ (1 << i)] - reference for i, stage in enumerate(STAGES)}
    family = {name: best[c.key]["reference_loss"] - reference for name, c in knockouts.items()}
    return {"stage_credit": shared, "stage_cost": unique, "family_cost": family}


def freeze_loss(settings, config, scene, targets, weights):
    active, fixed, _, _ = model.policy(config)
    theta = np.where(active, settings, fixed)
    if not warp.certified(theta[full.WARP]):
        return {"loss": None, "reason": "uncertified Warp after freezing"}
    _, result = oracle.replay(theta, scene)
    return {"loss": optimizer.replay_loss(result - targets, weights)}


def comparisons(labels, rows, best, reference, leave_out):
    losses = {bits: best[c.key]["reference_loss"] for bits, c in rows.items()}

    def enabled(bits):
        return [name for i, name in enumerate(labels) if bits & (1 << i)]

    result = []
    for bits, config in rows.items():
        result.append({"enabled": enabled(bits),
                       "configuration": config.key, "loss": losses[bits],
                       "cost": losses[bits] - reference, "degrees": config.degrees,
                       "optimization_limited": losses[bits] < reference - LOSS_TOL})
    # Compare the cost of each knob with each possible combination of the others.
    marginals = []
    for i, label in enumerate(labels):
        for bits in rows:
            if bits & (1 << i):
                continue
            with_control = bits | (1 << i)
            cost = losses[bits] - losses[with_control]
            marginals.append({"control": label, "other_enabled": enabled(bits),
                              "cost": cost, "optimization_limited": cost < -LOSS_TOL,
                              "leave_one_start_out": {
                                  start: view[rows[bits].key]["reference_loss"]
                                  - view[rows[with_control].key]["reference_loss"]
                                  for start, view in leave_out.items()}})
    interactions = []
    for i, first in enumerate(labels):
        for j, second in enumerate(labels[:i]):
            a, b = 1 << i, 1 << j
            for bits in rows:
                if not bits & (a | b):
                    none, left, right, both = (losses[x] for x in (bits, bits | a, bits | b, bits | a | b))
                    interactions.append({"pair": [second, first], "other_enabled": enabled(bits),
                                         "joint_excess": none - left - right + both,
                                         "optimization_limited": (
                                             min(none - max(left, right), min(left, right) - both) < -LOSS_TOL)})
    return {"labels": labels, "rows": result, "marginals": marginals, "interactions": interactions}


def compare_history(provenance, current, baseline):
    result = {"report_sha256": baseline["report_sha256"],
              "mismatched_provenance": [key for key, value in provenance.items() if baseline.get(key) != value]}
    if result["mismatched_provenance"]:
        return result

    previous = baseline["full"]
    regions = {}
    for name, score in current["scores"]["regions"].items():
        before, after = previous["regions"][name], score["p95_delta_e"]
        regions[name] = {"count": score["count"], "historical_p95_delta_e": before, "p95_delta_e": after,
                         "change": None if before is None or after is None else after - before}
    return {**result, "full": {key: value for key, value in previous.items() if key != "regions"},
            "gain_locked": baseline["gain_locked"], "regional_p95": regions}


def report(cube_path, fits, historical=None):
    if fits.get("control_order") != list(full.NAMES) or fits.get("fixed_settings") != full.FIXED_SETTINGS:
        raise ValueError("Fit control order or fixed settings differ from the current fitter")
    weights, profile = load_worker_profile(None)
    if (sha256(cube_path.read_bytes()).hexdigest() != fits["target_sha256"] or profile != fits["profile"]):
        raise ValueError("Fit provenance differs from the evaluation LUT or weight profile")
    stages, knockouts, experiments_by_name = experiments()
    configs = configurations()
    records = fits["records"]
    if set(records) != {c.key for c in configs}:
        raise ValueError("Study is missing or has unexpected configurations")
    for c in configs:
        expected = list(STARTS) if c.degrees else [None]
        if [row["start"] for row in records[c.key]] != expected:
            raise ValueError(f"Incomplete matched starts for {c.key}")
        active, fixed, _, _ = model.policy(c)
        for row in records[c.key]:
            native = np.array(row["settings"])
            full.to_unit(native)
            np.testing.assert_array_equal(native[~active], fixed[~active])
            if c.tied_exposure:
                np.testing.assert_array_equal(native[model.WARP_STOPS], native[model.WARP_STOPS[0]])
            if c.fixed_tone_scale:
                np.testing.assert_allclose(np.mean(np.log(native[model.LANDMARKS] / fixed[model.LANDMARKS])),
                                           0., rtol=0., atol=2e-12)

    best = winners(records)
    stage_bits = len(stages) - 1
    reference = best[stages[stage_bits].key]["reference_loss"]
    full_settings = np.array(best[stages[stage_bits].key]["settings"])
    measured = attribution(best, stages, knockouts)
    leave_out_best = {label: winners(records, label) for label in STARTS}
    leave_out = {label: attribution(view, stages, knockouts) for label, view in leave_out_best.items()}
    for view in [measured, *leave_out.values()]:
        view["ranks"] = {category: ranks(view[category])
                         for category in ("stage_credit", "stage_cost", "family_cost")}

    scene, targets = optimizer.inputs(cube_path)
    evaluate = scores.scorer(cube_path)
    configurations_out = {}
    for c in configs:
        record = best[c.key]
        loss = record["reference_loss"]
        if "jax_loss" in record:
            np.testing.assert_allclose(record["jax_loss"], loss, rtol=2e-4, atol=1e-4,
                                       err_msg=f"Differentiable and independent replay disagree for {c.key}")
        configurations_out[c.key] = {
            "families": sorted(c.families), "degrees": c.degrees, "tied_exposure": c.tied_exposure,
            "fixed_tone_scale": c.fixed_tone_scale, "fixed_high_gate": c.high_gate,
            "winner": record["start"], "loss": loss, "change_percent": 100 * (loss - reference) / reference,
            "scores": evaluate(record["settings"]), "starts": records[c.key],
        }

    def knockout(name, config, category):
        cost = measured[category][name]
        immediate = freeze_loss(full_settings, config, scene, targets, weights)
        refit = best[config.key]["reference_loss"]
        return {"name": name, "configuration": config.key, "degrees": config.degrees,
                "refit_loss": refit, "cost": cost, "change_percent": 100 * cost / reference,
                "frozen_recipe": immediate, "recovered_by_refit": (
                    None if immediate["loss"] is None else immediate["loss"] - refit),
                "rank": measured["ranks"][category][name],
                "leave_out_ranks": [v["ranks"][category][name] for v in leave_out.values()],
                "optimization_limited": cost < -LOSS_TOL or (
                    immediate["loss"] is not None and immediate["loss"] < refit - LOSS_TOL)}

    stage_table = []
    for i, name in enumerate(STAGES):
        item = knockout(name, stages[stage_bits ^ (1 << i)], "stage_cost")
        item.update(shapley=measured["stage_credit"][name], shapley_rank=measured["ranks"]["stage_credit"][name],
                    leave_out_shapley_ranks=[v["ranks"]["stage_credit"][name] for v in leave_out.values()])
        stage_table.append(item)
    family_table = [knockout(name, config, "family_cost") for name, config in knockouts.items()]
    nested = []
    for broad in configs:
        for reduced in configs:
            gap = best[broad.key]["reference_loss"] - best[reduced.key]["reference_loss"]
            if gap > LOSS_TOL and broad.contains(reduced):
                nested.append({"enclosing": broad.key, "restricted": reduced.key, "improvement": gap})
    full_key = Configuration().key
    provenance = {"target_sha256": fits["target_sha256"], "profile": profile,
                  "metric": "Photo-weighted mean squared Hellwig 2022 UCS delta E",
                  "ocio": {"version": oracle.ocio.__version__, "config": oracle.CONFIG,
                           "display": oracle.DISPLAY, "view": oracle.VIEW},
                  "off_grid": {"seed": scores.SAMPLE_SEED, "cell_interiors": 32**3, "neutral_ramp": scores.RAMP_COUNT,
                               "target": "tetrahedral interpolation in display-encoded Rec.709, gamma 2.4 to UCS"}}
    return {"target": cube_path.name, **provenance,
            "search": {"starts": STARTS, "seed": full_search.SEED, "max_iterations": full_search.MAX_ITERATIONS,
                       "workers": fits["workers"], "elapsed_seconds": fits["elapsed_seconds"]},
            "control_order": full.NAMES, "fixed_settings": full.FIXED_SETTINGS,
            "locked_reference": model.REFERENCE.tolist(), "families": FAMILIES,
            "full": full_key, "configurations": configurations_out, "stages": stage_table,
            "stage_coalitions": {bits: c.key for bits, c in stages.items()}, "family_knockouts": family_table,
            "substitutions": {name: comparisons(labels, rows, best, reference, leave_out_best)
                              for name, (labels, rows) in experiments_by_name.items()},
            "historical": None if historical is None else compare_history(provenance, configurations_out[full_key],
                                                                          historical),
            "leave_one_start_out": leave_out, "optimization_limited_comparisons": nested}


def markdown(data):
    configs = data["configurations"]
    full_row = configs[data["full"]]
    reference = full_row["loss"]
    lines = ["# Kodak 2383 control contributions", "",
             f"{len(configs)} distinct configurations. The full {full_row['degrees']}-control winner scored "
             f"**{reference:.6f}** photo-weighted mean squared ΔE. All fitted configurations received the same "
             "four start identities. "
             f"The study used {len(data['search']['workers'])} workers for "
             f"{data['search']['elapsed_seconds']/60:.1f} minutes.", "",
             f"Every fit uses unity Saturation Gain, {data['fixed_settings']['tone_hk_influence']:.0%} "
             f"Tone H–K Influence, and a {data['fixed_settings']['input_white_nits']:g}-nit Tone Input White.", "",
             "Positive cost is an increase in replay loss when controls are locked. "
             "Ranks run from largest contribution (1) to smallest. Rank ranges omit each start in turn. "
             "† marks an optimization-limited comparison where a more constrained recipe scored better.", ""]

    def table(title, headers, rows):
        lines.extend([f"## {title}", "", "| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"])
        lines.extend("| " + " | ".join(map(str, values)) + " |" for values in rows)
        lines.append("")

    def rank_range(values):
        return f"{min(values)}–{max(values)}"

    def region_values(region):
        if not region["count"]:
            return [0, "—", "—", "—"]
        return [region["count"], f"{region['p95_delta_e']:.4f}",
                f"{region['mean_signed_lightness']:+.4f}", f"{region['mean_signed_chroma']:+.4f}"]

    def marked(text, row):
        return text + (" †" if row["optimization_limited"] else "")

    def knockout_row(row):
        immediate = row["frozen_recipe"]["loss"]
        recovered = row["recovered_by_refit"]
        return [marked(row["name"], row), row["degrees"],
                f"{row['cost']:+.5f}", f"{row['change_percent']:+.2f}%",
                "uncertified" if immediate is None else f"{immediate-reference:+.5f}",
                "—" if recovered is None else f"{recovered:+.5f}"]

    historical = data["historical"]
    if historical and historical["mismatched_provenance"]:
        mismatches = ", ".join(historical["mismatched_provenance"])
        lines.extend(["## Historical fit comparison", "", f"Historical provenance differs for {mismatches}.", ""])
    elif historical:
        prior = historical["full"]
        models = [("Historical full model", prior), ("Historical with Gain locked", historical["gain_locked"]),
                  ("Current full model", {**full_row["scores"], "degrees": full_row["degrees"], "loss": reference})]
        table("Historical fit comparison", ["Model", "Free controls", "Loss", "Loss change vs historical full",
                                             "Off-grid mean ΔE", "Off-grid P95 ΔE", "Gray P95 ΔE"],
              [[name, row["degrees"], f"{row['loss']:.6f}", f"{row['loss'] - prior['loss']:+.6f}",
                f"{row['uniform']['mean_delta_e']:.4f}", f"{row['uniform']['p95_delta_e']:.4f}",
                f"{row['gray_ramp']['p95_delta_e']:.4f}"] for name, row in models])
        lines.extend(["Both historical fits varied Tone H–K Influence and Tone Input White. The current run "
                      "applies all three constraints together. Each model had a four-start search.", ""])
        regional = [(name, row) for name, row in historical["regional_p95"].items() if row["count"] >= 32]
        largest = sorted(regional, key=lambda item: abs(item[1]["change"]), reverse=True)[:6]
        table("Largest regional P95 changes from the historical full fit",
              ["Target region (≥32 samples)", "Count", "Historical P95 ΔE", "Current P95 ΔE", "Change"],
              [[name, row["count"], f"{row['historical_p95_delta_e']:.4f}", f"{row['p95_delta_e']:.4f}",
                f"{row['change']:+.4f}"] for name, row in largest])

    columns = ["Group locked", "Free controls", "Refit cost", "% of full loss", "Immediate cost", "Recovered"]
    table("Stage contributions", columns + ["Unique rank (LOO)", "Shapley credit", "Credit rank (LOO)"],
          [knockout_row(row) + [f"{row['rank']} ({rank_range(row['leave_out_ranks'])})",
                                f"{row['shapley']:+.5f}",
                                f"{row['shapley_rank']} ({rank_range(row['leave_out_shapley_ranks'])})"]
           for row in sorted(data["stages"], key=lambda r: r["shapley_rank"])])
    lines.extend(["Shapley credit averages a stage’s marginal improvement across all six-stage orderings. "
                  "The credits sum to the measured improvement from the all-locked reference.", ""])
    table("Control families", columns + ["Rank (LOO)", "Off-grid mean ΔE", "Off-grid P95 ΔE"],
          [knockout_row(row) + [f"{row['rank']} ({rank_range(row['leave_out_ranks'])})",
                                f"{configs[row['configuration']]['scores']['uniform']['mean_delta_e']:.4f}",
                                f"{configs[row['configuration']]['scores']['uniform']['p95_delta_e']:.4f}"]
           for row in sorted(data["family_knockouts"], key=lambda r: r["rank"])])

    for name, study in data["substitutions"].items():
        rows = []
        for row in study["rows"]:
            scores_for_fit = configs[row["configuration"]]["scores"]
            rows.append([", ".join(row["enabled"]) or "None", row["degrees"],
                         f"{row['loss']:.5f}", marked(f"{row['cost']:+.5f}", row),
                         f"{scores_for_fit['uniform']['mean_delta_e']:.4f}",
                         f"{scores_for_fit['uniform']['p95_delta_e']:.4f}",
                         f"{scores_for_fit['gray_ramp']['p95_delta_e']:.4f}"])
        table(name, ["Adjustable in comparison", "Free controls", "Loss", "Cost vs full",
                     "Off-grid mean ΔE", "Off-grid P95 ΔE", "Gray P95 ΔE"], rows)
        for interaction in study["interactions"]:
            extra = interaction["other_enabled"]
            context = " with " + ", ".join(extra) + " adjustable" if extra else ""
            excess = marked(f"{interaction['joint_excess']:+.5f}", interaction)
            lines.append(f"- {' and '.join(interaction['pair'])}{context} have a joint omission cost "
                         f"{excess} relative to the sum of their individual costs.")
        lines.append("")

    regional = []
    for row in data["substitutions"]["Hue exposure and density"]["rows"]:
        for start in range(0, 360, 60):
            region = configs[row["configuration"]]["scores"]["regions"][f"{start}<=h<{start+60}"]
            regional.append([", ".join(row["enabled"]) or "Neither", f"{start}–{start+60}°",
                             *region_values(region)])
    table("Hue exposure and density by target hue", ["Adjustable", "Hue", "Count", "P95 ΔE", "Mean ΔJ′",
                                                     "Mean ΔC′"], regional)
    gray = []
    chromatic = []
    for gate in ("0.25", "1"):
        for row in data["substitutions"][f"Source white and Adaptance (gate {gate})"]["rows"]:
            if "Adaptance" in row["enabled"]:
                score = configs[row["configuration"]]["scores"]
                bands = score["gray_by_lightness"]
                lightness = ("J<25", "25<=J<50", "50<=J<75", "J>=75")
                for label, band in zip(lightness, bands, strict=True):
                    gray.append([gate, ", ".join(row["enabled"]), label, *region_values(band)])
                for label in (*(f"{level}, C<5" for level in lightness), "C>=25"):
                    region = score["regions"][label]
                    chromatic.append([gate, ", ".join(row["enabled"]), label, *region_values(region)])
    table("Source white and Adaptance on the gray ramp", ["Gate", "Adjustable", "Target J′", "Count",
                                                          "P95 ΔE", "Mean ΔJ′", "Mean ΔC′"], gray)
    table("Source white and Adaptance by lightness and chroma", ["Gate", "Adjustable", "Target region", "Count",
                                                               "P95 ΔE", "Mean ΔJ′", "Mean ΔC′"], chromatic)

    lines.extend(["## Scoring and search limits", "",
                  f"The uniform diagnostic covers {data['off_grid']['cell_interiors']:,} interior points, "
                  "one per Cineon cell. The 128-point neutral ramp is scored separately. "
                  f"The full model’s uniform mean ΔE is {full_row['scores']['uniform']['mean_delta_e']:.4f}, "
                  f"its P95 is {full_row['scores']['uniform']['p95_delta_e']:.4f}, and its gray P95 "
                  f"is {full_row['scores']['gray_ramp']['p95_delta_e']:.4f}. Errors use the Kodak "
                  "cube’s encoded-RGB tetrahedral interpolant and the analytic NumPy/OCIO grade.", "",
                  f"{len(data['optimization_limited_comparisons'])} nested comparisons have a restricted "
                  "training replay loss lower than an enclosing fit. Their signed differences and both "
                  "configurations are recorded in report.json. These are observed four-start results for this LUT.",
                  "", "Report data include all native recipes, solver stops, regional P95, and signed J′ and C′ "
                  "errors by target hue, lightness and chroma, plus the gray ramp in four lightness bands.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    historical = json.loads(args.historical.read_text()) if args.historical else None
    data = report(args.cube, json.loads(args.fits.read_text()), historical)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "results.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
