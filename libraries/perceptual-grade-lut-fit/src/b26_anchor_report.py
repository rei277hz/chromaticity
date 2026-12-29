"""Screen fixed B26 highlight layouts and freeze the recommendation before 512 replay."""
import argparse
from math import isclose
from pathlib import Path
from statistics import median

from . import alt_order_run as run, b26_round_report as prior
from .a02_highlights import A02_1000
from .b26_anchors import FIXED, LOWS, PEAKS, SCREEN, SOURCE as FROZEN, WHITE
from .b26_round_report import BASELINE, BUDGET, CONTINUOUS, TEST, TRAIN, VIEW


MANDATORY = (*FIXED, 12, 13, 14)
FAMILIES = (range(15), range(15, 18), range(18, 21), range(21, 24))


def _references(layouts, reference):
    entries, inputs = layouts["next"], layouts["inputs"]
    prior.place.check_grades(tuple((g["grade"], g["mode"]) for g in inputs), all_grades=True)
    if (len(entries) != 24 or layouts["base"] != 1 or layouts["view"] != VIEW or layouts["expanded"]
            or reference["view"] != VIEW or reference["inputs"] != inputs or reference["selected"] != FROZEN):
        raise ValueError("Expected the fixed B26-003 study and 24 matched layouts")
    for i, entry in enumerate(entries):
        high = 1000. if i // 3 in (5, 7) else WHITE * 2.**2.5
        if (entry["index"] != i or not entry["legal"] or entry["dual"] != (i >= 18)
                or entry["low_ev"] != LOWS[i % 3] or not isclose(entry["tone_nits"], PEAKS[i // 3])
                or not isclose(entry["toning_nits"], high)):
            raise ValueError("Changed anchor order or values")
    refs = {FROZEN: reference["models"][FROZEN], CONTINUOUS: reference["continuous"],
            BASELINE: reference["references"][BASELINE]}
    if (refs[FROZEN]["design"] != entries[1]["design"]
            or refs[BASELINE]["design"] != A02_1000.fields()
            or any(r["inputs"] != inputs or r["view"] != VIEW or tuple(r["budget"]) != BUDGET
                   for r in refs.values())):
        raise ValueError("Mismatched reference design, inputs, view or fit budget")
    return refs


def _replays(layouts, entries, rows, budget):
    models = {}
    for entry, row in zip(entries, prior._used(rows, len(entries)), strict=True):
        i = entry["index"]
        if (entry != layouts["next"][i] or row["index"] != i or row["model"] != "rounded"
                or row["view"] != VIEW or row["inputs"] != layouts["inputs"]
                or row["design"] != entry["design"] or tuple(row["budget"]) != budget):
            raise ValueError("Unmatched anchor replay")
        for g, info in zip(row["grades"], layouts["inputs"], strict=True):
            if (g["grade"] != info["grade"] or g["mode"] != info["mode"]
                    or [t["start"] for t in g["trials"]] != list(range(budget[0]))
                    or any(not 0 <= t["iterations"] <= budget[1] for t in g["trials"])):
                raise ValueError("Changed grade order, mode or start budget")
        error = max(prior._host(g["mode"], g, "host", TRAIN) for g in row["grades"])
        models[str(i)] = dict(row, entry=entry, output_hits=prior._audit(row), max_host_error=error)
    return models


def _compare(row, ref, metrics):
    stats = prior.compare(row, ref, metrics)
    if "validation" in metrics:
        pairs = stats["pairs"]
        name = max(pairs, key=lambda g: pairs[g]["validation"])
        stats.update(worst_validation_grade=name, worst_validation=pairs[name]["validation"])
    return stats


def shortlist(models):
    """Preserve the required pairs, then add distinct screening winners and one matched single."""
    def score(i):
        row = models[str(i)]
        return len(row["audit"]["failures"]), row["against"][FROZEN]["holdout"], i

    strongest = min(range(18, 24), key=score)
    picks = [*MANDATORY, *(min(family, key=score) for family in FAMILIES),
             min((i for i in range(18) if i % 3 != 1), key=score), strongest - 6]
    return [models[str(i)]["entry"] for i in dict.fromkeys(picks)]


def screen(layouts, reference, rows):
    _references(layouts, reference)
    models = _replays(layouts, layouts["next"], rows, SCREEN)
    for row in models.values():
        row["against"] = {FROZEN: _compare(row, models["1"], TRAIN)}
        row["failures"] = row["audit"]["failures"]
    return dict(stage="screen", inputs=layouts["inputs"], view=VIEW, expanded=layouts["expanded"],
                models=models, next=shortlist(models), pairs=paired(models, TRAIN))


def _travel(row):
    return tuple(row["audit"][k] for k in ("output_endpoints", "grade_near", "output_near"))


def recommend(models):
    """Require a paired accuracy gain from either extra control, then prefer simpler close layouts."""
    def extra(row):
        return row["entry"]["dual"] or row["entry"].get("white", False)

    def score(key):
        return models[key]["against"][CONTINUOUS]["holdout"], int(key)

    for row in models.values():
        row["failures"] = prior.failures(row)
    singles = [k for k, row in models.items() if not extra(row) and not row["failures"]]
    best_single = min(singles, key=score, default=None)
    for row in models.values():
        if not extra(row):
            continue
        if best_single is None:
            row["failures"].append("no passing single for comparison")
            continue
        ref = models[best_single]
        gain = row["against_single"] = _compare(row, ref, TRAIN)
        if gain["holdout"] > -2. + 1.e-12:
            row["failures"].append("less than 2% gain vs best single")
        if gain["worst"] > 10. + 1.e-12:
            row["failures"].append("grade over 10% worse vs best single")
        if row["audit"]["output_endpoints"] > ref["audit"]["output_endpoints"]:
            row["failures"].append("more active Output endpoints vs best single")

    def preference(k):
        row = models[k]
        entry = row["entry"]
        shared = entry["tone_nits"] == entry["toning_nits"] == 1000.
        return extra(row), entry["low_ev"] == -4.25, not shared, _travel(row), score(k)

    passing = [k for k, row in models.items() if not row["failures"]]
    if not passing:
        return dict(best_single=None, selected=None)
    best = min(passing, key=score)
    close = [k for k in passing if score(k)[0] <= score(best)[0] + 1. + 1.e-12
             and all(x <= y for x, y in zip(_travel(models[k]), _travel(models[best]), strict=True))]
    return dict(best_single=best_single, selected=min(close, key=preference))


def paired(models, metrics):
    """Compare refits differing in exactly one anchor choice."""
    pairs = [("shared", i, i - 3) for i in (*range(15, 18), *range(21, 24))]
    pairs.extend(("half-stop", i, i - i % 3 + 1) for i in range(24) if i % 3 != 1)
    pairs.extend(("dual", i, i - 6) for i in range(18, 24))
    return [dict(change=kind, candidate=str(i), reference=str(j), **_compare(models[str(i)], models[str(j)], metrics))
            for kind, i, j in pairs if str(i) in models and str(j) in models]


def confirm(layouts, reference, screened, rows):
    refs = _references(layouts, reference)
    if (screened["stage"] != "screen" or screened["inputs"] != layouts["inputs"] or screened["view"] != VIEW
            or screened["next"] != shortlist(screened["models"])):
        raise ValueError("Changed anchor shortlist")
    models = _replays(layouts, screened["next"], rows, BUDGET)
    for row in models.values():
        row["against"] = {k: _compare(row, ref, TRAIN) for k, ref in refs.items()}
    return dict(stage="confirm", inputs=layouts["inputs"], view=VIEW, models=models,
                pairs=paired(models, TRAIN), **recommend(models))


def validated_row(entry, chosen, item, refs):
    """Attach the independent chart without mutating the 256 decision."""
    if (chosen["entry"] != entry or item["index"] != entry["index"] or item["view"] != VIEW
            or item["design"] != chosen["design"] or item["design"] != entry["design"]
            or set(item["grades"]) != {g["grade"] for g in chosen["grades"]}):
        raise ValueError("Mismatched validation view, design or grades")
    row = dict(chosen, grades=[], validation_inverse_failures=[])
    for g, frozen in zip(chosen["grades"], refs[FROZEN]["grades"], strict=True):
        name = g["grade"]
        score = item["grades"][name]
        if frozen["grade"] != name or score["inputs"] != frozen["inputs"]:
            raise ValueError("Changed independent chart, grade return or photo profile")
        error = prior._host(g["mode"], score, "validation_host", TEST)
        row["max_host_error"] = max(row["max_host_error"], error)
        fields = (*TEST, "inputs", "validation_host", "roundtrip", "validation_highlights")
        row["grades"].append(dict(g, **{k: score[k] for k in fields}))
        if score["roundtrip"]["failures"] or score["roundtrip"]["max_ratio"] > 1.:
            row["validation_inverse_failures"].append(name)
    row["omit_start"] = list(prior._starts(row["grades"]))
    row["against"] = {k: _compare(row, ref, TRAIN + TEST) for k, ref in refs.items()}
    return row


def veto(winner, models):
    if winner is None:
        return "No layout passed confirmation."
    if models[winner]["validation_inverse_failures"]:
        names = ", ".join(models[winner]["validation_inverse_failures"])
        return f"Layout {winner} failed the signed 512 inverse check on {names}."
    return None


def validate(layouts, reference, decision, scores):
    """Add descriptive 512 results and enforce only the signed inverse veto."""
    refs = _references(layouts, reference)
    if (decision["stage"] != "confirm" or decision["inputs"] != layouts["inputs"] or decision["view"] != VIEW
            or reference["export_blocked"]):
        raise ValueError("Changed confirmation or blocked reference")
    chosen = decision["models"]
    models = {key: validated_row(layouts["next"][int(key)], row, item, refs)
              for (key, row), item in zip(chosen.items(), prior._used(scores, len(chosen)), strict=True)}
    return dict(decision, stage="validation", models=models, pairs=paired(models, TRAIN + TEST),
                export_blocked=veto(decision["selected"], models))


def _diagnostics(row, final):
    def typical(values):
        present = [v for v in values if v is not None]
        return f"{median(present):.4g}" if present else "—"

    grades = row["grades"]
    for field in ("peak_curvature", "terminal_slope", "independence"):
        yield typical(g["curve"][field] for g in grades)
    for field in (("highlights", "validation_highlights") if final else ("highlights",)):
        for threshold in ("203", "1000"):
            yield typical(g[field][threshold]["mse"] for g in grades)


def summary(report):
    models = report["models"]
    final = report["stage"] == "validation"
    yield "# B26 Precision · Fixed Tone and Toning anchors"
    yield ""
    if final:
        if report["export_blocked"]:
            yield f'**Export blocked.** {report["export_blocked"]}'
        else:
            winner = report["selected"]
            yield f'**Layout {winner} recommended.** {models[winner]["entry"]["label"]}.'
        yield ""
        yield ("Each grade used four starts of up to 500 steps. The 256 photographic holdout must stay "
               "within +2% mean and +10% worst grade of continuous B26. A second Tone input must also "
               "reduce mean error by at least 2% against the best passing single, with no grade over 10% "
               "worse and no additional active Output endpoints. Within one percentage point of the best "
               "passing mean, layouts with at least as much travel favor fewer controls, half stops and "
               "shared 1000-nit anchors. Uniform and 512 errors are descriptive. A failed signed inverse "
               "blocks export.")
    else:
        ids = ", ".join(str(entry["index"]) for entry in report["next"])
        yield (f"**Screen only.** Confirm layouts {ids}. Each grade used two starts of up to 100 steps. "
               "The screen compares every layout with layout 1 under this same short budget.")
    yield ""
    yield ("Mean and worst are changes in photographic UCS MSE against B26-003, with equal weight for "
           "two Open XYZ and seven OpenDRT v1.1.0 display grades. Lower is better. Tone and Toning Highlights "
           "are in nits. Low is Toning Low Midtones in EV relative to 203 nits. Dual Tone keeps the first "
           "highlight anchor near 287 nits. Hits exclude defaults and inactive controls.")
    yield ""
    extra = " Mean 512 | Worst 512 |" if final else ""
    yield (f"| ID | Tone | Toning | Low | Mean 256 | Worst 256 |{extra} Grade hits | Blocked | Output hits | "
           + ("256 checks | Inverse 512 |" if final else "Audit | Confirm |"))
    yield "|---|" + "---:|" * (10 if final else 8) + "---|---|"
    for key in sorted(models, key=int):
        row = models[key]
        entry, metrics, audit = row["entry"], row["against"][FROZEN], row["audit"]
        tone = ("287 + " if entry["dual"] else "") + f'{entry["tone_nits"]:.1f}'
        values = [key, tone, f'{entry["toning_nits"]:.1f}', f'{entry["low_ev"]:g}',
                  f'{metrics["holdout"]:+.3f}%', f'{metrics["worst"]:+.3f}%']
        if final:
            values += [f'{metrics["validation"]:+.3f}%', f'{metrics["worst_validation"]:+.3f}%']
        values += [str(audit[k]) for k in ("grade_endpoints", "grade_blocked", "output_endpoints")]
        values.append(", ".join(row["failures"]) or "pass")
        values.append((", ".join(row["validation_inverse_failures"]) or "pass") if final
                      else ("yes" if entry in report["next"] else "no"))
        yield "| " + " | ".join(values) + " |"
    if final:
        yield ""
        yield "## Matched reference comparisons"
        yield ""
        single = report["best_single"]
        if single is not None:
            yield f"Layout {single} was the lowest-error passing single on the 256 holdout."
            yield ""
        yield ("| ID | Continuous 256 | Worst 256 | Continuous 512 | A02_1000 256 | A02_1000 512 | "
               "vs single 256 | Worst vs single | Uniform vs B26-003 256 | Uniform vs B26-003 512 |")
        yield "|---|" + "---:|" * 9
        for key in sorted(models, key=int):
            row = models[key]
            cont, a02 = row["against"][CONTINUOUS], row["against"][BASELINE]
            frozen = row["against"][FROZEN]
            pair = row.get("against_single")
            dual = f'{pair["holdout"]:+.3f}% | {pair["worst"]:+.3f}%' if pair else "— | —"
            yield (f'| {key} | {cont["holdout"]:+.3f}% | {cont["worst"]:+.3f}% | {cont["validation"]:+.3f}% | '
                   f'{a02["holdout"]:+.3f}% | {a02["validation"]:+.3f}% | {dual} | '
                   f'{frozen["uniform_holdout"]:+.3f}% | {frozen["uniform_validation"]:+.3f}% |')
        yield ""
        yield "## Grade groups and sensitivity to starting settings"
        yield ""
        yield ("The first four columns compare each group with B26-003. The last three show how many "
               "of 36 starts reached 500 steps and the largest mean and individual holdout increases "
               "when removing each start in turn from that layout. The remaining training objectives "
               "choose the replacement settings.")
        yield ""
        yield "| ID | Open 256 | Open 512 | Display 256 | Display 512 | At limit | Omit mean | Omit worst |"
        yield "|---|" + "---:|" * 7
        for key in sorted(models, key=int):
            row = models[key]
            groups = row["against"][FROZEN]["groups"]
            values = [f'{groups[group]["mean"][k]:+.3f}%' for group in ("xyz", "display")
                      for k in ("holdout", "validation")]
            omissions = row["omit_start"]
            values.append(str(sum(o["at_limit"] for o in omissions)))
            values.extend(f'{max(o[k] for o in omissions):+.3f}%' for k in ("mean", "worst"))
            yield "| " + key + " | " + " | ".join(values) + " |"
    yield ""
    yield "## Paired changes"
    yield ""
    yield ("Each comparison changes one design choice. Shared moves Toning Highlights from 1148 to 1000 nits. "
           "Half-stop moves Low from −4.25 EV. Dual adds a Tone input near 287 nits while keeping 1000 nits.")
    yield ""
    yield "| Change | ID vs reference | Mean 256 | Worst 256 |" + extra
    yield "|---|---|---:|---:|" + ("---:|---:|" if final else "")
    for pair in report["pairs"]:
        values = [pair["change"], pair["candidate"] + " vs " + pair["reference"],
                  f'{pair["holdout"]:+.3f}%', f'{pair["worst"]:+.3f}%']
        if final:
            values += [f'{pair["validation"]:+.3f}%', f'{pair["worst_validation"]:+.3f}%']
        yield "| " + " | ".join(values) + " |"
    yield ""
    yield "## Curve and highlight diagnostics"
    yield ""
    yield ("Each column gives the median across grades with a measurement. Peak curvature covers "
           "the Tone intervals above White. Independence is the fraction of squared response left "
           "after projecting out the other input from White to 10,000 nits. Highlight MSE uses "
           "supported source pixels with XYZ Y × 203 above each threshold in nits. The subsets overlap. "
           "A dash means no measurement was available.")
    yield ""
    yield ("| ID | Peak curvature | Terminal slope | Independence | 256 >203 | 256 >1000 |"
           + (" 512 >203 | 512 >1000 |" if final else ""))
    yield "|---|" + "---:|" * (7 if final else 5)
    for key in sorted(models, key=int):
        yield "| " + key + " | " + " | ".join(_diagnostics(models[key], final)) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("layouts", "reference", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--row", type=Path, action="append", required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--screen", action="store_true")
    stage.add_argument("--confirm", type=Path)
    stage.add_argument("--decision", type=Path)
    args = parser.parse_args()
    layouts, reference = run.read(args.layouts), run.read(args.reference)
    rows = [run.read(p) for p in args.row]
    if args.screen:
        result = screen(layouts, reference, rows)
    elif args.confirm:
        result = confirm(layouts, reference, run.read(args.confirm), rows)
    else:
        result = validate(layouts, reference, run.read(args.decision), rows)
    run.save(args.output_dir, result)
    if not args.confirm:
        (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n")


if __name__ == "__main__":
    main()
