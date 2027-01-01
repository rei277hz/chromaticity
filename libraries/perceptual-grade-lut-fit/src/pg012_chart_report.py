"""Matched continuous chart comparison and the independent modCAM16 rounding decision."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

from . import pg01_spec, pg012_spec


CHARTS = {"jmh": pg012_spec, "cam": pg01_spec}
CASES = {"free": "Free peaks", "fixed": "1,000 nit peaks"}
LANDMARKS = ("Tone Low Midtones", "Tone Midtones", "Tone peak", "Toning Shadows",
             "Toning Low Midtones", "Toning Midtones", "Toning peak", "Black endpoint",
             "Raw saturation pivot", "Regional low", "Regional lower bend", "Regional mid",
             "Regional upper bend", "Regional peak", "Black start")
SPLITS = ("train", "holdout", "validation", "uniform_holdout", "uniform_validation")
METRICS = ("mix", "cam", "oklch", "oklch-plus")


def landmarks(space, positions):
    result = {}
    for i, (key, x) in enumerate(zip(LANDMARKS, positions, strict=True)):
        if i in (0, 1, 3, 4, 5):
            key += " (EV)"
            x = math.log2(CHARTS[space].nits(x) / 203.)
        elif i in (2, 6, 13):
            key += " (nits)"
            x = CHARTS[space].nits(x)
        elif i in (7, 14):
            key += " (native)"
        result[key] = x
    return result


def aggregate(values, modes):
    if sorted(modes.values()) != ["aces"] * 7 + ["xyz"] * 2 or modes.keys() != values.keys():
        raise ValueError("Expected the two Open XYZ and seven display grades")
    if any(not math.isfinite(x) or x <= 0. for x in values.values()):
        raise ValueError("Invalid normalized loss")
    xyz, display = (mean(x for k, x in values.items() if modes[k] == group) for group in ("xyz", "aces"))
    return {"Open XYZ": xyz, "Display": display, "Balanced": .5 * (xyz + display), "Equal grades": mean(values.values())}


def pressure(fits):
    counts = Counter((s["scope"], s["status"]) for r in fits.values() for s in r["travel_status"].values())
    return dict(grade_hits=counts["grade", "endpoint"], blocked=counts["grade", "blocked"],
                output_hits=counts["output", "endpoint"], near=counts["grade", "near"] + counts["output", "near"])


def summarize(row):
    modes = {g: r["mode"] for g, r in row["fits"].items()}
    scores = {s: {m: aggregate({g: v[s][m] for g, v in row["scores"].items()}, modes)
                  for m in METRICS} for s in SPLITS}
    precision = {}
    for split, diag in row["diagnostics"].items():
        precision[split] = {}
        for dtype, limit in (("float32", "0.01"), ("float64", "2e-08")):
            data = diag["precision"][dtype]
            if data.keys() != modes.keys():
                raise ValueError("Incomplete precision replay")
            precision[split][dtype] = dict(
                maximum=max(r["maximum"] for r in data.values()),
                p999=max(r["photo_p999"] for r in data.values()),
                samples=sum(r["samples"] for r in data.values()),
                misses=sum(r["thresholds"][limit]["count"] for r in data.values()),
                signed_misses=sum(r["signed"]["thresholds"][limit]["count"] for r in data.values()))
    return dict(scores=scores, pressure=pressure(row["fits"]), precision=precision)


def change(x, y):
    return 100. * (x / y - 1.)


def compare(rows):
    """Never pair different peak policies or a rounded model with a continuous chart."""
    if set(rows) != set(CASES):
        raise ValueError("Incomplete matched study")
    reference = rows["fixed"]["cam"]
    identity = None
    result = {}
    for case, pair in rows.items():
        if set(pair) != set(CHARTS):
            raise ValueError("Incomplete chart pair")
        for space, row in pair.items():
            choice = row["placement"]
            if (not choice or choice["space"] != space or choice["fixed"] != (case == "fixed")
                    or choice["next"][0]["positions"] != row["positions"]
                    or len(choice["seeds"]) != 4 or any(s["artificial"] for s in choice["seeds"])):
                raise ValueError("Unmatched continuous placement")
            if case == "fixed" and any(abs(CHARTS[space].nits(row["positions"][i]) - 1000.) > 1.e-6
                                       for i in (2, 6, 13)):
                raise ValueError("Expected three fixed peaks")
            if row["diagnostics"]["reserve"]["frames"] != reference["diagnostics"]["reserve"]["frames"]:
                raise ValueError("Different reserve scenes")
            records = {}
            for g, fit in row["fits"].items():
                opt = fit["optimizer"]
                if (fit["space"] != space or fit["positions"] != row["positions"]
                        or len(fit["controls"]) != (60 if fit["mode"] == "xyz" else 63)
                        or (fit["steps"], opt["pilot_steps"], len(opt["pilot"]["work"]), len(opt["fit"]["work"]),
                            len(opt["linear"]["fallback"]["work"])) != (500, 12, 4, 4, 2)):
                    raise ValueError("Changed Grade or confirmation budget")
                records[g] = fit["inputs"], fit["ungraded_mse"], row["scores"][g]["external"]
            if identity is not None and records != identity:
                raise ValueError("Different targets, chart, normalizers or profile")
            identity = records
        jmh, cam = (summarize(pair[k]) for k in CHARTS)
        delta = {s: {m: {k: change(x, jmh["scores"][s][m][k]) for k, x in cam["scores"][s][m].items()}
                     for m in METRICS} for s in SPLITS}
        grades = {g: {s: change(pair["cam"]["scores"][g][s]["mix"], pair["jmh"]["scores"][g][s]["mix"])
                      for s in SPLITS} for g in reference["fits"]}
        result[case] = dict(jmh=jmh, cam=cam, change_pct=delta, grades_pct=grades)
    return result


def diagnostics(out, items):
    out += ["", "The open Grade round trip stores AP1 between passes. Error is the largest absolute channel "
            "difference divided by one plus the absolute input of that channel. Counts include zero-weight pixels. "
            "P99.9 is the largest weighted per-grade percentile. The reserve uses equal samples per scene.", "",
            "| Layout | Dataset | Samples × grades | f64 > 2e−8 | f64 max | f32 > 0.01 (signed) | f32 P99.9 | f32 max |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, _, summary in items:
        for split, p in summary["precision"].items():
            lo, hi = p["float32"], p["float64"]
            out.append(f"| {label} | {split} | {hi['samples']:,} | {hi['misses']} | {hi['maximum']:.3g} | "
                       f"{lo['misses']} ({lo['signed_misses']}) | {lo['p999']:.3g} | {lo['maximum']:.3g} |")
    out += ["", "Shadow edits use the 512 chart and 18 reserve EXRs as diagnostics only. A failed reach can "
            "leave no matched edits, making the corresponding response statistics uninformative.", "",
            "| Layout | Dataset | Mean / max overlap | Mean / min independent | Max spill EV | Flags |",
            "|---|---|---:|---:|---:|---|"]
    for label, row, _ in items:
        for split in ("512", "reserve"):
            data = row["diagnostics"][split]["shadow"]
            s = data["splits"]["independent"]
            flags = ", ".join(data["failures"]) or "Pass"
            out.append(f"| {label} | {split} | {s['mean_overlap']:.1%} / {s['max_overlap']:.1%} | "
                       f"{s['mean_unique']:.1%} / {s['min_unique']:.1%} | {data['maximum_spill_ev']:.5f} | {flags} |")


def continuous_report(rows, summary):
    out = ["# PG 0.1.2 JMh and PG 0.1.2 modCAM16", "",
           "Both architectures use 60 Grade sliders and three forward-only Output sliders. The free search fits "
           "15 landmarks. The constrained search fits 12 and pins Tone, Toning and Regional Saturation peaks to "
           "1,000 nits. Each uses four joint starts of up to 300 steps, then four fresh per-grade starts with 12 "
           "pilot and up to 500 main steps plus two constrained Linear starts. All choices precede the 512 and "
           "reserve replays.", "",
           "## Continuous fits", "",
           "Lower is better. Each metric is a mean squared error divided by that grade’s ungraded training error "
           "in the same space. Mix averages modCAM16-UCS, Oklch and Oklch+. Balanced gives Open XYZ and OpenDRT "
           "v1.1.0 display equal weight. Δ is 100 × (modCAM16 / JMh − 1). The photographic profile uses 100 scenes.", "",
           "| Peaks | Sample | Group | JMh | modCAM16 | Δ |", "|---|---|---|---:|---:|---:|"]
    items = []
    for case, name in CASES.items():
        pair = summary[case]
        for split in SPLITS:
            for group, pct in pair["change_pct"][split]["mix"].items():
                values = [pair[k]["scores"][split]["mix"][group] for k in CHARTS]
                out.append(f"| {name} | {split} | {group} | {values[0]:.7f} | {values[1]:.7f} | {pct:+.2f}% |")
        for k in CHARTS:
            row = rows[case][k]
            items.append((row["code"].removeprefix("PG 0.1.2 ") + " " + case, row, pair[k]))
    for case, name in CASES.items():
        out += ["", "### " + name, "", "| Grade | Group | JMh 256 holdout | modCAM16 | Δ | JMh 512 | modCAM16 | Δ |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for g, delta in summary[case]["grades_pct"].items():
            mode = rows[case]["jmh"]["fits"][g]["mode"]
            line = f"| {g} | {'Open XYZ' if mode == 'xyz' else 'Display'} |"
            for s in ("holdout", "validation"):
                j, c = (rows[case][k]["scores"][g][s]["mix"] for k in CHARTS)
                line += f" {j:.7f} | {c:.7f} | {delta[s]:+.2f}% |"
            out.append(line)
        out += ["", "| Balanced 256 holdout | JMh | modCAM16 | Δ |", "|---|---:|---:|---:|"]
        for metric, label in zip(METRICS[1:], ("modCAM16-UCS", "Oklch", "Oklch+"), strict=True):
            j, c = (summary[case][k]["scores"]["holdout"][metric]["Balanced"] for k in CHARTS)
            out.append(f"| {label} | {j:.7f} | {c:.7f} | {change(c, j):+.2f}% |")
    out += ["", "### Continuous landmarks", "",
            "EVs are relative to 203 nits. Native Black values use J for JMh and J_A for modCAM16. The raw "
            "pivot uses M or C divided by absolute lightness. Regional positions are fractions of the diagram axis.", "",
            "| Landmark | " + " | ".join(label for label, _, _ in items) + " |", "|---|---:|---:|---:|---:|"]
    positions = [landmarks(r["placement"]["space"], r["positions"]) for _, r, _ in items]
    for key in positions[0]:
        out.append(f"| {key} | " + " | ".join(f"{v[key]:.5f}" for v in positions) + " |")
    out += ["", "A reset at the 0.00125 nit source minimum leaves no room for positive Toe Lift. "
            "Regional low cannot be negative. Such boundary placements are diagnostic. The rounding grid "
            "requires strict interior positions.", "",
            "| Layout | Seed | Steps | Converged | Landmark bounds | Grade endpoints | Blocked | Output endpoints | Near |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|"]
    for label, row, s in items:
        win = row["placement"]["next"][0]
        p = s["pressure"]
        out.append(f"| {label} | {win['seed']} | {win['iterations']} | {'Yes' if win['converged'] else 'No'} | "
                   f"{', '.join(win['boundaries']) or 'None'} | {p['grade_hits']} | {p['blocked']} | "
                   f"{p['output_hits']} | {p['near']} |")
    diagnostics(out, items)
    return out


def rounding(out, reference, decision, frozen, replay, initial=None, repeats=None):
    out += ["", "## modCAM16 rounding", "",
            "The baseline here is continuous modCAM16 with three fixed peaks. Each grade contributes equally "
            "to mean percentage change on the 256 photographic holdout. A candidate must meet the +2% mean and "
            "+10% individual limits, preserve regional shape and pass the shadow edit tests.", "",
            "| Candidate | Mean Δ | Worst Δ | Worst grade | Grade endpoints / blocked | Output endpoints | Rejections |",
            "|---|---:|---:|---|---:|---:|---|"]
    if decision["inputs"] != reference["placement"]["inputs"]:
        raise ValueError("Rounding used a different training set")
    for k, item in decision["models"].items():
        d = item["decision"]
        for g, fit in item["fits"].items():
            expected = change(fit["losses"]["holdout"]["mix"], reference["scores"][g]["holdout"]["mix"])
            if fit["space"] != "cam" or not math.isclose(expected, d["changes"][g], abs_tol=1.e-9):
                raise ValueError("Rounding must use the fixed modCAM16 baseline")
        out.append(f"| {k} | {d['mean']:+.2f}% | {d['worst']:+.2f}% | {d['worst_grade']} | "
                   f"{d['grade_hits']} / {d['blocked']} | {d['output_hits']} | {', '.join(d['reasons']) or 'Pass'} |")
    if decision["models"]:
        out += ["", "The shadow figures below give the less favorable of training and holdout. "
                "Overlap limits are 80% mean and 90% maximum. Independent energy must reach 15% mean and "
                "5% minimum. Spill must stay within 0.025 EV.", "",
                "| Candidate | Tone low EV | Black start → end | Mean / max overlap | Mean / min independent | Spill EV |",
                "|---|---:|---:|---:|---:|---:|"]
        for key, item in decision["models"].items():
            u = item["usability"]
            data = u["splits"].values()
            pos = item["positions"]
            ev = math.log2(pg01_spec.nits(pos[0]) / 203.)
            out.append(f"| {key} | {ev:.3f} | {pos[14]:g} → {pos[7]:g} | "
                       f"{max(s['mean_overlap'] for s in data):.2%} / {max(s['max_overlap'] for s in data):.2%} | "
                       f"{min(s['mean_unique'] for s in data):.2%} / {min(s['min_unique'] for s in data):.2%} | "
                       f"{u['maximum_spill_ev']:.5f} |")
    if decision["selected"] is None:
        if frozen["final"] is not None or replay is not None:
            raise ValueError("Unqualified layout exported")
        out += ["", "**No rounded layout qualified.** The Toning Shadows sweep requires a passing origin. "
                "There is no selected model or settings export."]
        return None
    item, sweep = frozen["final"], frozen["sweep"]
    if item["decision"]["reasons"] or replay["fits"] != item["fits"] or replay["positions"] != item["positions"]:
        raise ValueError("Invalid rounded replay")
    if [r["positions"] for r in initial["rows"]] != [r["positions"] for r in sweep["rows"]]:
        raise ValueError("Toning Shadows repeats used a different grid")
    checked = set(initial["isolated"]) | set(repeats["isolated"])
    if set(sweep["isolated"]) - checked:
        raise ValueError("A newly isolated failure still needs both neighboring starts")
    out += ["", f"The grid selected **{decision['selected']}**. Each half stop below compares with the "
            "same rounded origin refitted with four fresh starts and one transfer. Isolated failures get "
            "both adjacent transfers as well. The first column of changes shows the original results for "
            "repeated points.", "", "| Toning Shadows EV | Before repeat, mean / worst | Mean Δ | Worst Δ | Worst grade |",
            "|---:|---:|---:|---:|---|"]
    for i, row in enumerate(sweep["rows"]):
        d = row["change"]
        old = initial["rows"][i]["change"]
        before = f"{old['mean']:+.2f}% / {old['worst']:+.2f}%" if i in checked else "—"
        out.append(f"| {row['ev']:.3f} | {before} | {d['mean']:+.2f}% | {d['worst']:+.2f}% | {d['worst_grade']} |")
    chosen = sweep["rows"][sweep["recommended"]]
    out += ["", f"The sweep recommended {chosen['ev']:.3f} EV."]
    if frozen["recheck"]:
        check = frozen["recheck"]
        trial = check["decision"]
        holdout = check["usability"]["splits"]["holdout"]
        outcome = ("Kept the origin due to " + ", ".join(trial["reasons"])
                   if trial["reasons"] else "Accepted the raised landmark")
        out += ["", f"The four fresh starts gave {trial['mean']:+.2f}% mean and {trial['worst']:+.2f}% worst "
                f"against the continuous fixed-peak layout. Peak holdout overlap was {holdout['max_overlap']:.2%}. "
                f"{outcome}."]
    d = item["decision"]
    out += ["", f"Final change from continuous fixed-peak modCAM16 is {d['mean']:+.2f}% on average "
            f"and {d['worst']:+.2f}% worst.", "", "| Landmark | Continuous | Rounded |", "|---|---:|---:|"]
    original = landmarks("cam", reference["positions"])
    rounded = landmarks("cam", item["positions"])
    for k, x in rounded.items():
        out.append(f"| {k} | {original[k]:.5f} | {x:.5f} |")
    out += ["", "| Grade | Fixed 256 | Rounded 256 | Δ | Fixed 512 | Rounded 512 | Δ |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for grade, scores in replay["scores"].items():
        previous = reference["scores"][grade]
        if (previous["external"] != scores["external"] or
                reference["fits"][grade]["inputs"] != item["fits"][grade]["inputs"]):
            raise ValueError("Unmatched rounded replay")
        line = f"| {grade} |"
        for split in ("holdout", "validation"):
            base, value = previous[split]["mix"], scores[split]["mix"]
            line += f" {base:.7f} | {value:.7f} | {change(value, base):+.2f}% |"
        out.append(line)
    diag = summarize(replay)
    diagnostics(out, [("Rounded modCAM16", replay, diag)])
    return dict(format="pg012-modcam16-v1", code=replay["code"], space="cam", positions=item["positions"],
                landmarks={k: round(x, 10) for k, x in rounded.items()}, cone_sha256=replay["cone_sha256"],
                view="opendrt-1.1.0-standard", metrics=METRICS[1:], decision=d, diagnostics=diag,
                grades={k: dict(inputs=r["inputs"], controls=r["controls"], holdout=r["losses"]["holdout"],
                                validation=replay["scores"][k]["validation"], external=replay["scores"][k]["external"])
                        for k, r in item["fits"].items()})


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", nargs=3, action="append", required=True)
    parser.add_argument("--screen", type=Path, action="append")
    for key in ("decision", "initial-sweep", "repeats", "frozen", "final", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    rows = {k: {} for k in CASES}
    for case, space, path in args.continuous:
        if space in rows[case]:
            raise ValueError("Duplicate continuous result")
        rows[case][space] = read(path)
    summary = compare(rows)
    out = continuous_report(rows, summary)
    report = dict(continuous=rows, comparison=summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.decision:
        decision, frozen, replay = map(read, (args.decision, args.frozen, args.final))
        initial, repeats = read(args.initial_sweep), read(args.repeats)
        picked = rounding(out, rows["fixed"]["cam"], decision, frozen, replay, initial, repeats)
        screens = [read(path) for path in args.screen]
        if any(s["inputs"] != decision["inputs"] for s in screens):
            raise ValueError("Mismatched training screens")
        report.update(screens=screens, rounding=decision, initial_sweep=initial,
                      additional_repeats=repeats.get("isolated", []), frozen=frozen, final=replay)
        (args.output_dir / "selected.json").write_text(json.dumps(picked, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n".join(out) + "\n")
    (args.output_dir / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
