"""Report the control match, short refits and inverse diagnostics separately."""
import argparse
import json
from pathlib import Path
from statistics import fmean


def read(path):
    return json.loads(path.read_text())


def change(value, baseline):
    return 100. * (value / baseline - 1.)


def scores(rows, baseline, split):
    loss = {g: r["losses"][split]["mix"] for g, r in rows.items()}
    delta = {g: change(v, baseline[g]["losses"][split]["mix"]) for g, v in loss.items()}
    return dict(mean=fmean(loss.values()), mean_percent=fmean(delta.values()),
                worst=max(delta, key=delta.get), change_percent=delta)


def precision(rows, checks):
    summary = {}
    for stage in next(iter(checks.values())):
        items = [v[stage] for v in checks.values()]
        summary[stage] = dict(maximum=max(v["maximum"] for v in items),
                              worst_p99=max(v["p99"] for v in items),
                              tolerance=items[0]["tolerance"],
                              **{k: sum(v[k] for v in items) for k in
                                 ("misses", "samples", "supported_misses", "nonnegative_misses")})
    full = [v for r in rows.values() for v in r["inverse"].values()]
    summary["grade64"] = dict(maximum=max(v["error"] for v in full), tolerance=2.e-8,
                              samples=sum(v["samples"] for v in full), misses=sum(v["failures"] for v in full),
                              nonnegative_misses=sum(v["nonnegative_failures"] for v in full),
                              supported_misses=sum(v["supported_failures"] for v in full))
    return summary


def matched_fits(fits, budget):
    needed = {g for rows in fits.values() for g, r in rows.items() if r["linear"]["fallback"] is not None}
    result = {}
    for name, rows in fits.items():
        missing = {g for g in needed if rows[g]["linear"]["fallback"] is None}
        if missing != budget[name].keys():
            raise ValueError("Unequal slider refit budget")
        result[name] = {g: budget[name][g] if g in missing and budget[name][g]["improved"] else r
                        for g, r in rows.items()}
    return result


def summarize(calibration, fits, checks, budget):
    base = fits["current"]
    matched = matched_fits(fits, budget)
    if len(base) != 9 or len(calibration["probes"]) != 48:
        raise ValueError("Incomplete comparison")
    summary = {}
    for name, pair in calibration["coefficients"].items():
        rows = fits[name]
        if rows.keys() != base.keys() or checks[name].keys() != base.keys():
            raise ValueError("Unpaired charts or precision measurements")
        for g, row in rows.items():
            stamp, reference = row["provenance"], base[g]["provenance"]
            if (row["grade"] != g or row["variant"] != name or stamp["design"]["coefficients"] != pair
                    or stamp["inputs"]["weights_sha256"] != calibration["profile"]["weights_sha256"]
                    or any(stamp[k] != reference[k] for k in ("inputs", "view", "ungraded_mse"))
                    or row["validation"] != base[g]["validation"]
                    or (row["pilot_steps"], row["fit_steps"]) != (12, 60)):
                raise ValueError(f"Inconsistent fit for {name} on {g}")
        held = calibration["holdout"][name]
        red = [i for i, (k, v) in enumerate(calibration["probes"]) if k == "warp_radial_density_red" and v > 0.]
        summary[name] = dict(
            response=held["mix"], response_percent=change(held["mix"], calibration["holdout"]["current"]["mix"]),
            red_increase=fmean(held["edits"][i] for i in red),
            holdout=scores(rows, base, "holdout"), validation=scores(rows, base, "validation"),
            matched={split: scores(matched[name], matched["current"], split)
                     for split in ("holdout", "validation")},
            limits={g: r["hits"] for g, r in rows.items() if r["hits"]},
            inverse=precision(rows, checks[name]))
    return summary


def markdown(cal, summary):
    lines = [
        "# Warp Density matching",
        "",
        "## Isolated edits relative to PG 0.1",
        "",
        "The ray scale preserves J² + aM + bM². Current PG 0.1.2 holds J fixed.",
        "The match score averages the squared error in the change across 48 edits and three",
        "metrics. Each metric uses its own PG 0.1 training response energy as the divisor.",
        "Red + averages the +25% and +75% Red Density edits on the held-out chart points.",
        "Lower scores mean a closer match. The split also determines the visual shortlist.",
        "",
        "| Model | a | b | Train | Holdout | Change | Red + |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary.items():
        a, b = cal["coefficients"][name]
        lines.append(f"| {name} | {a:.10g} | {b:.10g} | {cal['train'][name]['mix']:.6f} | "
                     f"{item['response']:.6f} | {item['response_percent']:+.2f}% | {item['red_increase']:.6f} |")
    lines += [
        "",
        "### Red Density +75%",
        "",
        "Each swatch starts at h = 30° and M = J, with neutral J evaluated at 203 × 2^EV nits.",
        "All changes use the same coordinates, including PG 0.1. Y is relative to 203 nits.",
        "H–K is the PG 0.1 magnitude. Negative AP1 components remain signed.",
        "",
        "| EV | Model | ΔY | ΔJ | ΔM | Δh (°) | ΔH–K | Lowest AP1 component after edit |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sample in cal["swatches"]:
        if (sample["key"], sample["amount"], sample["saturation"]) != ("warp_radial_density_red", 75., 1.):
            continue
        for name, delta in sample["changes"].items():
            cells = " | ".join(f"{delta[k]:.5f}" for k in ("Y", "J", "M", "hue", "HK", "min_ap1"))
            lines.append(f"| {sample['ev']:+g} | {name} | {cells} |")
    lines += [
        "",
        "## Short refits",
        "",
        "Two starts per grade, 12 pilot and up to 60 main steps. Seven display looks use",
        "OpenDRT v1.1.0. Two use open XYZ. Each loss column is the mean of nine photographic",
        "losses. Each change column averages the nine within-grade percentages relative to",
        "the matched current refit. Positive means a worse fit.",
        "",
        "| Model | Holdout | Change | Validation | Change | Limit hits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.items():
        cells = " | ".join(f"{s['mean']:.7f} | {s['mean_percent']:+.3f}%" for s in (row["holdout"], row["validation"]))
        lines.append(f"| {name} | {cells} | {sum(map(len, row['limits'].values()))} |")
    lines += [
        "",
        "### Check with an equal slider refit budget",
        "",
        "If any design required a constrained Linear refit on a grade, give every design",
        "the same pass on that grade. Reuse existing refits. Select on the penalized training",
        "objective. This diagnostic leaves the main results and the visual shortlist unchanged.",
        "",
        "| Model | Holdout | Change | Validation | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in summary.items():
        cells = " | ".join(f"{s['mean']:.7f} | {s['mean_percent']:+.3f}%" for s in item["matched"].values())
        lines.append(f"| {name} | {cells} |")
    for split in ("holdout", "validation"):
        names = [k for k in summary if k != "current"]
        lines += ["", f"### {split.title()} change by grade", "",
                  "Each cell gives the standard result followed by the equal-budget check.", "",
                  "| Grade | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for g in summary["current"][split]["change_percent"]:
            cells = " | ".join(f"{summary[k][split]['change_percent'][g]:+.3f}% / "
                               f"{summary[k]['matched'][split]['change_percent'][g]:+.3f}%" for k in names)
            lines.append(f"| {g} | {cells} |")
    lines += [
        "",
        "## Open round trips",
        "",
        "These use the standard solver settings. Error is abs(restored − input) / (1 + abs(input))",
        "in the worst channel. Warp uses J and",
        "the two M components. Full Grade stores and reloads AP1. Both charts include all",
        "signed samples. Supported counts failures with positive photographic weight.",
        "Uncoupled repeats float32 with the same fitted sliders and fixed J in Warp.",
        "",
        "| Model | Stage and precision | Samples | Tolerance | Worst | Misses | Nonnegative | Supported |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.items():
        for stage, v in row["inverse"].items():
            lines.append(f"| {name} | {stage.replace('_', ' ')} | {v['samples']:,} | {v['tolerance']:.0e} | "
                         f"{v['maximum']:.5g} | {v['misses']} | {v['nonnegative_misses']} | {v['supported_misses']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("calibration", "fits", "precision", "budget", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    cal = read(args.calibration)
    fits = {name: {p.stem: read(p) for p in sorted((args.fits / name).glob("*.json"))}
            for name in cal["coefficients"]}
    checks = {p.stem: read(p) for p in args.precision.glob("*.json")}
    budget = {p.stem: read(p) for p in args.budget.glob("*.json")}
    summary = summarize(cal, fits, checks, budget)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    data = dict(summary=summary, calibration=cal, refits=fits, precision=checks, budget=budget)
    (output / "report.json").write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    (output / "summary.md").write_text(markdown(cal, summary))


if __name__ == "__main__":
    main()
