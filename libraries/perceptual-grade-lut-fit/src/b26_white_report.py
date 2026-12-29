"""Compare White Contrast with fixed 1000-nit Tone layouts on the B26 charts."""
import argparse
from pathlib import Path
from statistics import median

from . import alt_order_run as run, b26_anchor_report as anchors, b26_white
from .b26_anchor_report import BUDGET, CONTINUOUS, FROZEN, TEST, TRAIN, VIEW, recommend


INDICES = range(24, 30)


def _inputs(layouts, reference, original, stage):
    refs = anchors._references(layouts, reference)
    if (original["stage"] != stage or original["inputs"] != layouts["inputs"] or original["view"] != VIEW
            or not set(map(str, anchors.MANDATORY)).issubset(original["models"])):
        raise ValueError("Expected matching B26 anchor comparisons")
    for key, row in original["models"].items():
        if (row["entry"] != layouts["next"][int(key)] or row["design"] != row["entry"]["design"]
                or row["inputs"] != layouts["inputs"] or row["view"] != VIEW or tuple(row["budget"]) != BUDGET):
            raise ValueError("Changed anchor reference, profile or budget")
    entries = [b26_white.entry(layouts, i) for i in INDICES]
    return refs, entries


def _pairs(original, models):
    return original["pairs"] + [dict(change="white", candidate=str(i), reference=str(i - 12),
                                     **models[str(i)]["against_matched"]) for i in INDICES]


def confirm(layouts, reference, original, rows):
    refs, entries = _inputs(layouts, reference, original, "confirm")
    extended = dict(layouts, next=layouts["next"] + entries)
    white = anchors._replays(extended, entries, rows, BUDGET)
    models = {k: dict(row) for k, row in original["models"].items()}
    for key, row in white.items():
        row["against"] = {k: anchors._compare(row, ref, TRAIN) for k, ref in refs.items()}
        row["against_matched"] = anchors._compare(row, models[str(int(key) - 12)], TRAIN)
    models.update(white)
    result = recommend(models)
    if result["best_single"] != original["best_single"]:
        raise ValueError("Changed best passing unmodified single")
    best = min(white, key=lambda k: (white[k]["against"][CONTINUOUS]["holdout"], int(k)))
    return dict(stage="confirm", inputs=layouts["inputs"], view=VIEW, original_selected=original["selected"],
                models=models, pairs=_pairs(original, models), best_white=best, **result)


def validate(layouts, reference, original, decision, scores):
    """Keep the 256 choice, using the original validation for previously confirmed layouts."""
    refs, entries = _inputs(layouts, reference, original, "validation")
    if (reference["export_blocked"] or decision["stage"] != "confirm" or decision["view"] != VIEW
            or decision["inputs"] != layouts["inputs"] or decision["original_selected"] != original["selected"]
            or decision["best_single"] != original["best_single"]
            or decision["models"].keys() != original["models"].keys() | set(map(str, INDICES))):
        raise ValueError("Changed White Contrast confirmation or reference")
    models = dict(original["models"])
    for key, old in models.items():
        chosen = decision["models"][key]
        if (old["design"] != chosen["design"] or old["failures"] != chosen["failures"]
                or any(a["unit"] != b["unit"] or any(a[k] != b[k] for k in TRAIN)
                       for a, b in zip(old["grades"], chosen["grades"], strict=True))):
            raise ValueError("Original anchor controls or scores changed before validation")
    for entry, item in zip(entries, scores, strict=True):
        key = str(entry["index"])
        row = anchors.validated_row(entry, decision["models"][key], item, refs)
        row["against_matched"] = anchors._compare(row, models[str(int(key) - 12)], TRAIN + TEST)
        if decision["best_single"] is not None:
            row["against_single"] = anchors._compare(row, models[decision["best_single"]], TRAIN + TEST)
        models[key] = row
    return dict(decision, stage="validation", models=models, pairs=_pairs(original, models),
                export_blocked=anchors.veto(decision["selected"], models))


def _changes(stats):
    if stats is None:
        return "—"
    return f'{stats["holdout"]:+.2f}% / {stats["validation"]:+.2f}%'


def summary(report):
    models = report["models"]
    yield "# B26 Precision · White Contrast with a 1000-nit Tone anchor"
    yield ""
    if report["export_blocked"]:
        yield f'**Export blocked.** {report["export_blocked"]}'
    else:
        key = report["selected"]
        yield f'**Layout {key} recommended.** {models[key]["entry"]["label"]}.'
    yield ""
    best = report["best_white"]
    row = models[best]
    if row["failures"]:
        status = "It was ineligible because of " + ", ".join(row["failures"]) + "."
    elif row["validation_inverse_failures"]:
        status = "It failed the signed 512 inverse check."
    else:
        status = "It passed the eligibility checks."
    yield (f'Layout {best} had the lowest mean 256 holdout change among the White Contrast layouts '
           f'({row["against"][CONTINUOUS]["holdout"]:+.2f}% against continuous B26). {status}')
    yield ""
    yield ("Each row adds White Contrast to the indicated single-anchor layout, keeping Toning landmarks fixed. "
           "The two Open XYZ and seven OpenDRT v1.1.0 display grades each used four starts of up to 500 steps. "
           "Changes give the equal-weight mean percentage change in photographic UCS MSE on 256 holdout / "
           "512 replay. Negative means less error.")
    yield ""
    single = report["best_single"]
    if single is not None:
        yield (f"Layout {single} was the best passing single without an additional control. "
               f'Before testing White Contrast the recommendation was layout {report["original_selected"]}.')
        yield ""
    yield ("The original 256 limits remain +2% mean and +10% worst grade against continuous B26. "
           "An extra control requires at least 2% improvement against the best passing single, no grade over "
           "10% worse and no extra active Output endpoints. Within one percentage point, simpler controls "
           "and landmarks win if travel is at least as good. A failed 512 inverse vetoes export. "
           "The 512 scores never change the choice.")
    yield ""
    yield "| ID vs matched | Toning high nits | Low EV | Matched | B26-003 | Best single | Worst vs single 256 | Continuous |"
    yield "|---|" + "---:|" * 7
    for i in INDICES:
        row = models[str(i)]
        e, best = row["entry"], row.get("against_single")
        worst = f'{best["worst"]:+.2f}%' if best else "—"
        yield (f'| {i} vs {i-12} | {e["toning_nits"]:.1f} | {e["low_ev"]:g} | {_changes(row["against_matched"])} | '
               f'{_changes(row["against"][FROZEN])} | {_changes(best)} | {worst} | '
               f'{_changes(row["against"][CONTINUOUS])} |')
    yield ""
    yield "## Paired changes by grade group"
    yield ""
    yield "| ID | Open XYZ | Display | Worst grade on 256 | Uniform 256 / 512 | 256 checks | 512 inverse |"
    yield "|---|---:|---:|---|---:|---|---|"
    for i in INDICES:
        row = models[str(i)]
        stats = row["against_matched"]
        groups = stats["groups"]
        issues = ", ".join(row["failures"]) or "pass"
        inverse = ", ".join(row["validation_inverse_failures"]) or "pass"
        yield (f'| {i} | {_changes(groups["xyz"]["mean"])} | {_changes(groups["display"]["mean"])} | '
               f'{stats["worst_grade"]} {stats["worst"]:+.2f}% | {stats["uniform_holdout"]:+.2f}% / '
               f'{stats["uniform_validation"]:+.2f}% | {issues} | {inverse} |')
    yield ""
    yield "## Control travel and sensitivity"
    yield ""
    yield ("White settings show minimum / median / maximum in stops across grades. White slope is the median "
           "at the White knot for the matched fit and the fit with White Contrast. Near means at most "
           "5% travel remains in one direction. At limit counts starts reaching 500 steps. Omit is the "
           "largest change in mean holdout when dropping one start and choosing by training objective.")
    yield ""
    yield ("| ID | White settings | White slope | Least room | White hits / near | Grade hits / blocked | "
           "Output hits | At limit | Omit |")
    yield "|---|" + "---:|" * 8
    for i in INDICES:
        row, matched = models[str(i)], models[str(i - 12)]
        checks = [a["travel"]["white_contrast"] for a in row["audit"]["grades"]]
        settings = [c["value"] for c in checks]
        slope, shifted = [median(g["curve"]["slopes"][3] for g in model["grades"]) for model in (matched, row)]
        room = min(min(c["room"]) for c in checks)
        hits, near = [sum(c["status"] == key for c in checks) for key in ("endpoint", "near")]
        audit, starts = row["audit"], row["omit_start"]
        yield (f'| {i} | {min(settings):+.3f} / {median(settings):+.3f} / {max(settings):+.3f} | '
               f'{slope:.3f} → {shifted:.3f} | {room:.1%} | {hits} / {near} | '
               f'{audit["grade_endpoints"]} / {audit["grade_blocked"]} | {audit["output_endpoints"]} | '
               f'{sum(t["at_limit"] for t in starts)}/36 | {max(t["mean"] for t in starts):+.2f}% |')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("layouts", "reference", "anchors", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--row", type=Path, action="append", required=True)
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    inputs = (run.read(args.layouts), run.read(args.reference), run.read(args.anchors))
    rows = [run.read(path) for path in args.row]
    if args.decision:
        result = validate(*inputs, run.read(args.decision), rows)
        run.save(args.output_dir, result)
        (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n")
    else:
        run.save(args.output_dir, confirm(*inputs, rows))


if __name__ == "__main__":
    main()
