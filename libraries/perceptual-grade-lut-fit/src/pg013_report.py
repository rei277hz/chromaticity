"""PG 0.1.3 placement, matched comparisons, rounding decision and frozen Grade settings."""
import argparse
import json
import math
from pathlib import Path

from . import pg012_chart_report as report, pg013_spec as spec


LABELS = {"baseline": "PG 0.1.2", "unchanged": "PG 0.1.3 at prior landmarks",
          "free": "Free peaks", "fixed": "1,000-nit peaks", "origin": "Rounded before Toning Shadows sweep",
          "final": "PG 0.1.3 rounded"}


def compare(rows):
    """Use one physical JMh chart, matched starts and the same two independent replays."""
    identity = None
    if set(rows) not in (set(LABELS), set(LABELS) - {"origin", "final"}):
        raise ValueError("Incomplete PG 0.1.3 comparison")
    baseline = rows["baseline"]
    if baseline["positions"] != rows["unchanged"]["positions"]:
        raise ValueError("The Warp comparison must keep all landmarks")
    if "final" in rows and any(x != y for i, (x, y) in enumerate(
            zip(rows["origin"]["positions"], rows["final"]["positions"], strict=True)) if i != 3):
        raise ValueError("Only Toning Shadows can move after the grid decision")
    result = {}
    for name, row in rows.items():
        variant = "jmh" if name == "baseline" else "pg013"
        if (row["code"] != ("PG 0.1.2 JMh" if variant == "jmh" else "PG 0.1.3")
                or row["cone_sha256"] != baseline["cone_sha256"]
                or row["diagnostics"]["reserve"]["frames"] != baseline["diagnostics"]["reserve"]["frames"]):
            raise ValueError("Changed model, reserve or Output")
        if name in ("fixed", "free"):
            placement = row["placement"]
            if (placement["space"] != variant or placement["fixed"] != (name == "fixed")
                    or len(placement["seeds"]) != 4
                    or placement["next"][0]["positions"] != row["positions"]
                    or any(t["artificial"] for t in placement["seeds"])):
                raise ValueError("Incomplete or mismatched search")
        if name != "free" and any(abs(spec.nits(row["positions"][i]) - 1000.) > 1.e-7 for i in (2, 6, 13)):
            raise ValueError("Expected 1,000-nit peaks")
        settings = {}
        for g, fit in row["fits"].items():
            opt = fit["optimizer"]
            if (fit["space"] != variant or fit["positions"] != row["positions"]
                    or set(fit["controls"]) != set(spec.GRADE_NAMES if fit["mode"] == "xyz" else spec.CONTROL_NAMES)
                    or (fit["steps"], opt["pilot_steps"], len(opt["pilot"]["work"]), len(opt["fit"]["work"]),
                        len(opt["linear"]["fallback"]["work"])) != (500, 12, 4, 4, 2)):
                raise ValueError("Mismatched controls or confirmation budget")
            settings[g] = fit["inputs"], fit["ungraded_mse"], row["scores"][g]["external"]
        if identity is not None and settings != identity:
            raise ValueError("Changed charts, grades, training normalization or photographic profile")
        identity = settings
        result[name] = dict(report.summarize(row), landmarks=report.landmarks("jmh", row["positions"]))
    return result


def freeze(row, decision):
    if row is None and decision is None:
        return None
    if (not row or not decision or decision["decision"]["reasons"] or row["code"] != "PG 0.1.3"
            or row["fits"] != decision["fits"] or row["positions"] != decision["positions"]):
        raise ValueError("Cannot freeze rejected or mismatched settings")
    landmarks = report.landmarks("jmh", row["positions"])
    for fit in row["fits"].values():
        if not all(map(math.isfinite, fit["controls"].values())):
            raise ValueError("Nonfinite control")
    return dict(format="pg013-v1", code=row["code"], space="jmh", warp_hk=spec.WARP_HK, positions=row["positions"],
                landmarks={k: round(x, 10) for k, x in landmarks.items()}, cone_sha256=row["cone_sha256"],
                view="opendrt-1.1.0-standard", metrics=report.METRICS[1:], decision=decision["decision"],
                diagnostics=report.summarize(row),
                grades={k: dict(inputs=r["inputs"], controls=r["controls"], holdout=r["losses"]["holdout"],
                                validation=row["scores"][k]["validation"], external=row["scores"][k]["external"])
                        for k, r in row["fits"].items()})


def sweep_audit(choice, initial, repeats, frozen):
    """Keep every retry attributable to the same rounded origin and half-stop grid."""
    if choice["selected"] is None:
        if frozen["final"] is not None:
            raise ValueError("Unexpected rounded layout")
        return []
    origin = choice["models"][choice["selected"]]
    sweep = frozen["sweep"]
    grid = [r["positions"] for r in sweep["rows"]]
    if (origin["decision"]["reasons"] or origin["positions"] != grid[0]
            or any([r["positions"] for r in s["rows"]] != grid for s in (initial, repeats))):
        raise ValueError("Toning Shadows sweep changed the rounding choice or grid")
    retries = set(initial["isolated"]) | set(repeats["isolated"])
    if set(sweep["isolated"]) - retries:
        raise ValueError("Incomplete Toning Shadows retries")
    check = frozen["recheck"]
    if (bool(sweep["recommended"]) != (check is not None)
            or check and check["positions"] != grid[sweep["recommended"]]):
        raise ValueError("Missing or mismatched fresh starts")
    lower = frozen.get("lower", [])
    expected = (grid[1:sweep["recommended"]][::-1] if check and check["decision"]["reasons"] else [])
    if [t["positions"] for t in lower] != expected:
        raise ValueError("Unmatched Toning Shadows half stops")
    chosen = next((r for r in ([check] if check else []) + lower if not r["decision"]["reasons"]), origin)
    if frozen["final"] != chosen:
        raise ValueError("Recheck cannot justify the selected settings")
    return [dict(ev=r["ev"], initial=r["change"], repeated=i in retries)
            for i, r in enumerate(initial["rows"])]


def summary(rows, scores, choice, frozen, screens, audit):
    lines = ["# PG 0.1.3 · Warp Density", "",
             f"Warp preserves J² + {spec.WARP_HK:g} M. Tone retains the native JMh spline on |J|. Each row fits the same nine grades.",
             "Balanced loss gives Open XYZ and OpenDRT equal weight. A lower value indicates a better fit.", "",
             "| Model | 256 Open XYZ | 256 Display | 256 Balanced | 512 Open XYZ | 512 Display | 512 Balanced "
             "| Grade hits | Blocked | Output hits |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in scores.items():
        line = f"| {LABELS[name]} |"
        for split in ("holdout", "validation"):
            for key in ("Open XYZ", "Display", "Balanced"):
                line += f" {data['scores'][split]['mix'][key]:.7f} |"
        p = data["pressure"]
        lines.append(line + f" {p['grade_hits']} | {p['blocked']} | {p['output_hits']} |")
    lines += ["", "Relative changes use the same grade group and evaluation set in PG 0.1.2. "
              "A negative percentage means lower error.", "",
              "| Model | 256 Open XYZ | 256 Display | 256 Balanced | 512 Open XYZ | 512 Display | 512 Balanced |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, data in scores.items():
        if name == "baseline":
            continue
        line = f"| {LABELS[name]} |"
        for split in ("holdout", "validation"):
            for key in ("Open XYZ", "Display", "Balanced"):
                base = scores["baseline"]["scores"][split]["mix"][key]
                line += f" {report.change(data['scores'][split]['mix'][key], base):+.2f}% |"
        lines.append(line)
    lines += ["", "| Landmark | " + " | ".join(LABELS[name] for name in scores if name != "unchanged") + " |",
              "|---|" + "---:|" * (len(scores) - 1)]
    for key in scores["baseline"]["landmarks"]:
        values = [d["landmarks"][key] for name, d in scores.items() if name != "unchanged"]
        lines.append(f"| {key} | " + " | ".join(f"{v:.7g}" for v in values) + " |")
    for name in ("free", "fixed"):
        winner = rows[name]["placement"]["next"][0]
        lines += ["", f"{LABELS[name]} used seed {winner['seed']} and {winner['iterations']} steps "
                  f"after {rows[name]['placement']['expansion']} search expansions. "
                  f"Active limits were {', '.join(winner['boundaries']) or 'absent'}."]
    lines += ["", "## Rounding", "",
              f"The training grids screened {sum(screens):,} placements across {len(screens)} searches. "
              "The support trials vary the start and end of Black falloff at exact grey. "
              "Each grade contributes equally to the mean change from fixed peaks on the 256 holdout. "
              "Peak overlap is the worse of training and holdout.",
              "", "| Layout | Mean | Worst | Grade hits | Blocked | Output hits | Black falloff J | Peak overlap "
              "| Rejections |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, item in choice["models"].items():
        d = item["decision"]
        for g, fit in item["fits"].items():
            delta = report.change(fit["losses"]["holdout"]["mix"], rows["fixed"]["scores"][g]["holdout"]["mix"])
            if (fit["space"] != "pg013" or fit["inputs"] != rows["fixed"]["fits"][g]["inputs"]
                    or not math.isclose(delta, d["changes"][g], abs_tol=1.e-9)):
                raise ValueError("Unmatched rounding comparison")
        worst = max(v["max_overlap"] for v in item["usability"]["splits"].values())
        v = item["positions"]
        lines.append(f"| {key} | {d['mean']:+.3f}% | {d['worst']:+.3f}% | {d['grade_hits']} | {d['blocked']} "
                     f"| {d['output_hits']} | {v[14]:g} → {v[7]:g} | {worst:.3%} | {', '.join(d['reasons']) or 'Pass'} |")
    if "final" in scores:
        lines += ["", f"Selected {choice['selected']} before the Toning Shadows sweep. "
                  "Retries add both neighboring transfers. Each change uses the matched sweep origin.", "",
                  "| Shadows EV | Before retry (mean / worst) | Mean | Worst | Worst grade |",
                  "|---:|---:|---:|---:|---|"]
        for item, attempt in zip(frozen["sweep"]["rows"], audit, strict=True):
            d = item["change"]
            m = attempt["initial"]
            before = f"{m['mean']:+.3f}% / {m['worst']:+.3f}%" if attempt["repeated"] else "—"
            lines.append(f"| {item['ev']:.3f} | {before} | {d['mean']:+.3f}% | {d['worst']:+.3f}% | "
                         f"{d['worst_grade']} |")
        if frozen["recheck"]:
            lines += ["", "Fresh fits at each tested half stop use the continuous 1,000-nit model as the baseline.",
                      "", "| Shadows EV | Mean | Worst | Worst grade | Rejections |", "|---:|---:|---:|---|---|"]
            for item in [frozen["recheck"], *frozen.get("lower", [])]:
                check = item["decision"]
                ev = math.log2(spec.nits(item["positions"][3]) / 203.)
                lines.append(f"| {ev:.3f} | {check['mean']:+.3f}% | {check['worst']:+.3f}% | "
                             f"{check['worst_grade']} | {', '.join(check['reasons']) or 'Pass'} |")
        d = frozen["final"]["decision"]
        lines += ["", f"The rounded model changed holdout error by {d['mean']:+.3f}% on average, "
                  f"with a worst change of {d['worst']:+.3f}% on {d['worst_grade']} relative to fixed peaks."]
        lines += ["", "## Per-grade changes from PG 0.1.2", "",
                  "| Grade | 256 baseline | 256 rounded | Change | 512 baseline | 512 rounded | Change |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, new in rows["final"]["scores"].items():
            line = f"| {name} |"
            for split in ("holdout", "validation"):
                before = rows["baseline"]["scores"][name][split]["mix"]
                after = new[split]["mix"]
                line += f" {before:.7f} | {after:.7f} | {report.change(after, before):+.3f}% |"
            lines.append(line)
    else:
        lines += ["", "No eligible rounded layout."]
    report.diagnostics(lines, [(LABELS[k], r, scores[k]) for k, r in rows.items()])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    known, _ = parser.parse_known_args()
    if known.standard:
        args = parser.parse_args()
        row = report.read(args.standard)
        if (row["positions"] != list(spec.POSITIONS) or len(row["fits"]) != 9 or
                any(r["warp_hk"] != spec.WARP_HK for r in row["fits"].values())):
            raise ValueError("Expected all nine fits using the adopted PG 0.1.3 settings")
        decision = dict(source="PG-Toning-001 and Warp Density coefficient audit",
                        reasons=[], **report.pressure(row["fits"]))
        selected = freeze(row, dict(decision=decision, fits=row["fits"], positions=row["positions"]))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "selected.json").write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")
        return
    for key in (*LABELS, "decision", "frozen", "initial-sweep", "repeats"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--screen", action="append", type=Path, required=True)
    args = parser.parse_args()
    rows = {name: report.read(getattr(args, name)) for name in LABELS}
    decision, frozen = report.read(args.decision), report.read(args.frozen)
    screens = [report.read(k) for k in args.screen]
    if (decision["inputs"] != rows["fixed"]["placement"]["inputs"]
            or any(t["inputs"] != decision["inputs"] or t["space"] != "pg013" for t in screens)):
        raise ValueError("Mismatched PG 0.1.3 rounding decision")
    audit = sweep_audit(decision, report.read(args.initial_sweep), report.read(args.repeats), frozen)
    counts = [t["count"] for grid in screens for t in grid.get("trials", [])]
    selected = freeze(rows["final"], frozen["final"])
    if selected is None:
        if rows["origin"] is not None:
            raise ValueError("Unexpected sweep origin")
        del rows["origin"]
        del rows["final"]
    elif rows["origin"]["fits"] != decision["models"][decision["selected"]]["fits"]:
        raise ValueError("Wrong pre-sweep fit")
    scores = compare(rows)
    output = args.output_dir
    output.mkdir(exist_ok=True, parents=True)
    complete = dict(results=rows, summary=scores, decision=decision, frozen=frozen, sweep_audit=audit, screens=screens)
    (output / "summary.md").write_text(summary(rows, scores, decision, frozen, counts, audit))
    for name, data in (("selected", selected), ("report", complete)):
        (output / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
