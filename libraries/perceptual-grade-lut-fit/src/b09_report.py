"""Compare B09 with re-audited, matched S3 and Peak references."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b01_report, b08_report, b09_decision, b09_metrics, b09_model, b09_search, linear
from .b09_starts import FACTORS, PEAK, S3


def collect(selection, rows, archive, budget):
    """Match both charts, all nine grade identities, both weights and all frozen starts."""
    if (archive["reference"] != S3 or tuple(archive["budget"]) != budget or not archive["validation_chart"]
            or archive["chart"] == archive["validation_chart"] or selection["chart"] != archive["chart"]
            or budget != b09_model.budget(budget[0]) or len(rows) != len(selection["next"]) + 2):
        raise ValueError("Mismatched B09 charts, budget or reference")
    targets = {grade: dict({k: t[k] for k in b08_report._LABELS}, orders={})
               for grade, t in archive["targets"].items()}
    if sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected all nine matched B09 grades")
    refs = [dict(code=k, design=archive["models"][k]["effective_design"], label=label, parent=k, penalty=0.)
            for k, label in ((S3, "B07 S3"), (PEAK, "B08 Peak CF-QO"))]
    entries = [*refs, *selection["next"]]
    models = {}
    for i, (entry, row) in enumerate(zip(entries, rows, strict=True)):
        code, design, _ = b09_model.entry({"next": entries}, i)
        if (row.get("penalty", 0.) != entry["penalty"] or (i >= 2 and not isinstance(design, b09_model.Design))):
            raise ValueError("Unexpected penalty or non-B09 challenger")
        b08_report._add_replay(targets, row, code, design, archive, budget)
        item = b09_metrics.metrics(design, entry, row["reset"], targets, budget)
        if i < 2:
            old = [t["orders"][code][w] for t in archive["targets"].values() for w in run.OBJECTIVES]
            item["archive_attempts"] = b09_metrics.attempts(old, budget)
            item["archive_flags"] = archive["models"][code]["audit"]["pressure"]
            if item["passed_fits"] != 18 or not item["reset"]:
                raise ValueError(f"Unusable reference {code}")
        models[code] = item
    for code, m in models.items():
        parent = m["parent"]
        if m["penalty"]:
            if (models[parent]["penalty"] or m["penalty"] not in b09_search.WEIGHTS
                    or any(v != models[parent]["effective_design"][k]
                           for k, v in m["effective_design"].items() if k != "seed")
                    or any([s["initial_unit"] for s in t["orders"][code][w]["starts"]] !=
                           [s["initial_unit"] for s in t["orders"][parent][w]["starts"]]
                           for t in targets.values() for w in run.OBJECTIVES)):
                raise ValueError("Penalty must change only the training objective")
            m["parent_effect"] = {part: b01_report._scores(targets, code, parent, part)["joint_change_pct"]
                                  for part in ("fit", "holdout", "validation")}
            m["parent_effect"]["flags"] = m["pressure"] - models[parent]["pressure"]
    return dict(chart=archive["chart"], validation_chart=archive["validation_chart"], models=models,
                reference=S3, peak=PEAK, budget=budget, targets=targets,
                factors=FACTORS[:budget[0]], **b09_decision.rank(models, (S3, PEAK)))


def pct(x):
    return "—" if x is None else f"{x:+.2f}%"


def singular_spreads(targets):
    """A zero radius maps that directional anchor onto the white axis."""
    for grade, row in targets.items():
        for code, fits in row["orders"].items():
            for weight, fit in fits.items():
                for s in fit["starts"]:
                    for name in ("cr_spread", "yb_spread"):
                        i = linear.NAMES.index(name)
                        if s["best_unit"][i] == 0. and linear.LOWER[i] == -100.:
                            if s["feasibility"]["passed"] or s["start"] == fit["start"]:
                                raise ValueError(f"Singular {name} passed feasibility")
                            yield (f'- {code} · {grade} · {weight} · start {s["start"]} was rejected. '
                                   f'{name} reached −100%, collapsing the directional anchor onto white '
                                   'and making the Linear matrix singular.')


def _scores(data):
    yield "| Layout | λ | Holdout | Photo | Worst | 512 | Flags | Near only | Stops ↓ | Fade | Peak κ | Checks |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for k in (S3, PEAK, *(k for k in data["ranking"] if k not in (S3, PEAK))):
        m = data["models"][k]
        name = m["label"] if k in (S3, PEAK) else k
        yield (f'| {name} | {m["penalty"]:g} | {pct(m["holdout"])} | {pct(m["photo"])} | {pct(m["worst"])} '
               f'| {pct(m["validation"])} | {m["pressure"]} | {m["near"]} | {m["headroom"]:.3f} '
               f'| {m["width"]:.2%} | {m["curvature"]:.2f} | {m["passed_fits"]}/18 |')


def _stops(data):
    yield "## Where the travel went"
    yield ""
    yield ("Flags count active, non-neutral controls once per selected fit across all panels. "
           "An exact stop, a blocked independent direction or a depleted old limit is sufficient. "
           "A widened control at or outside its former limit needs 5% remaining in that direction "
           "in position, isolated response and rendered chart response. Near-only excludes all flags. "
           "Starts, including rejected starts, are diagnostics. They do not count toward the goal.")
    yield ""
    yield "| Layout | Linear | Tone | Appearance | Toning | Warp | Output | Affected fits | Old crossed | Old depleted | Blocked | Exact |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for k, m in data["models"].items():
        a = m["audit"]
        panels = " | ".join(str(a["panels"][p]["problematic"])
                            for p in ("linear", "tone", "appearance", "toning", "warp", "output"))
        yield (f'| {k} | {panels} | {a["affected_pairs"]} | {a["old_limit"]} | {a["old_exhausted"]} '
               f'| {a["blocked"]} | {a["exact"]} |')
    yield ""
    yield ("The last three columns can overlap. Inward costs move one control up to 5% of the slider "
           "with the others fixed. Positive values mean higher held-out error. These costs cannot be added.")
    for code in dict.fromkeys(data["closest"].values()):
        if not code:
            continue
        m = data["models"][code]
        yield ""
        yield "### " + code + " · " + m["label"]
        yield ""
        yield f'Worst pair {m["worst_grade"]} ({m["worst_weight"]}) at {pct(m["worst"])}.'
        yield ""
        yield "| Control | Flags | Near only | Repeated end in starts | Median inward | Worst inward |"
        yield "|---|---:|---:|---:|---:|---:|"
        for name, r in sorted(m["audit"]["controls"].items(), key=lambda row: -row[1]["problematic"]):
            if r["problematic"] or r["repeat"]:
                yield (f'| {name} | {r["problematic"]} | {r["near_only"]} | {r["repeat"]} | '
                       f'{pct(r["inward_median"])} | {pct(r["inward_max"])} |')
        yield ""
        yield "| Grade | Fit | Control | Reason | Position ↓ / ↑ | Response ↓ / ↑ | Inward holdout |"
        yield "|---|---|---|---|---:|---:|---:|"
        for r in m["audit"]["events"]:
            cause = ", ".join(k for k in ("exact", "blocked", "old_exhausted") if r[k])
            step = pct(r["inward"]["holdout_pct"]) if r["inward"] else "—"
            position = " / ".join(f"{z:.1%}" for z in r["travel"])
            response = " / ".join(f"{min(x, y):.1%}" for x, y in zip(r["stage_travel"], r["chart_travel"]))
            yield (f'| {r["grade"]} | {r["weight"]} | {r["name"]} | {cause} | {position} | {response} | {step} |')

def sections(data):
    starts, limit = data["budget"]
    title = "Confirmation" if starts == 4 else "Short comparison"
    yield "# B09 · S3 travel and fade"
    yield ""
    yield (f"{title} with {starts} starts of up to {limit} steps. The reference is B07 S3. "
           "Lower raw modCAM16 UCS ΔE² is better. The holdout column averages 18 within-pair changes, "
           "photo averages nine. The independent 512 chart is descriptive only.")
    yield ""
    for k, label in (("raw", "Unpenalized"), ("penalized", "Penalized")):
        pick = data["picks"][k]
        closest = data["closest"][k]
        if pick:
            yield f"- {label} winner **{pick}**."
        elif closest:
            yield f"- {label} fits have no winner. Closest diagnostic is **{closest}**."
        else:
            yield f"- {label} fits have no numerically valid contender."
    yield ""
    yield ("Acceptance requires 18 valid fits, a neutral reset, at least 2 EV down, at least 10% terminal "
           "fade, peak curvature at most 20, zero flags, at most +5% overall and photo holdout and at most "
           "+20% on any one matched pair. The preferred values are 3 EV and curvature at most 15.")
    yield ""
    yield from _scores(data)
    yield ""
    yield "## Designs and exclusions"
    yield ""
    for k in data["ranking"]:
        m = data["models"][k]
        excluded = ", ".join(m["reasons"]) or "eligible"
        bounds = ", ".join(m["placement_limits"]) or "none"
        yield (f'- **{k}** · {m["label"]} · {m["controls"]["aces"]} display controls · '
               f'{m["constants"]} independent coordinates · {excluded}. '
               + (f'Placement reached {bounds}.' if m["placement_limits"] else 'Placement stayed interior.'))
    yield ""
    yield ("Placement limits apply to shared geometry and are listed separately from slider flags. "
           "Regional controls use independent saturation landmarks. The full-domain peak includes both signs "
           "and all input saturations. The JSON includes every continuous coordinate and unrounded fit.")
    yield ""
    yield "## Cost of adding a travel penalty"
    yield ""
    yield ("Each λ multiplies the A02 training loss of that pair and the sum of squared travel deficits "
           "inside the outer tenth of each slider, with the reset exempt. The matched raw parent has identical "
           "landmarks and initial settings. Negative flag changes mean fewer exhausted controls.")
    yield ""
    yield "| Layout | Raw parent | λ | Flags Δ | Training | Holdout | 512 |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for k, m in data["models"].items():
        if m["penalty"]:
            p = m["parent_effect"]
            yield (f'| {k} | {m["parent"]} | {m["penalty"]} | {p["flags"]:+d} | {pct(p["fit"])} | '
                   f'{pct(p["holdout"])} | {pct(p["validation"])} |')
    yield ""
    yield from _stops(data)
    yield ""
    yield "## Numerical and starting-point checks"
    yield ""
    yield ("Starts use the original two local draws. Confirmation also uses the two wider draws at 25% and "
           "50% of their original offsets from reset. Training feasibility chooses the winner for each pair "
           "before replay. The open round-trip tolerance is 2×10⁻⁸. Only Tone may use a numerical inverse.")
    yield ""
    yield "| Layout | Rejected starts | Iteration cap | Exact hits in starts | Reset wins | Max open error |"
    yield "|---|---:|---:|---:|---:|---:|"
    for k, m in data["models"].items():
        a = m["attempts"]
        error = "—" if m["roundtrip"] is None else f'{m["roundtrip"]:.2g}'
        yield (f'| {k} | {a["rejected"]}/{starts * 18} | {a["at_cap"]} | {m["audit"]["starts_exact"]} '
               f'| {a["reset_selected"]} | {error} |')
    yield ""
    if starts == 4:
        yield from singular_spreads(data["targets"])
        for k in (S3, PEAK):
            m = data["models"][k]
            old = m["archive_attempts"]["by_start"][2:]
            fresh = m["attempts"]["by_start"][2:]
            yield (f'- {m["label"]} rejected {sum(r["rejected"] for r in old)}/36 original wide starts '
                   f'and {sum(r["rejected"] for r in fresh)}/36 moderated starts. The original archive '
                   f'had {m["archive_flags"]} flags under the B08 audit.')
        yield ""
        yield "## Short comparison"
        yield ""
        yield from _scores(data["short"])
        yield ""
    yield "## Source floor and design screens"
    yield ""
    yield ("The first four runs keep S3’s destinations and saturation geometry fixed. The fifth also sets "
           "the upper endpoint to peak and the bend to 0.90. Lowering the floor alone adds travel without "
           "moving the neutral curve. These ratios use all training pixels after the sampled search and "
           "divide each error by its A02_1000 training loss. The early counts use nominal positions only.")
    yield ""
    for key, title in (("screens", "30-step screens"), ("placements", "40-step placements")):
        yield "### " + title
        yield ""
        yield "| Layout | Change | Training ratio | Nominal hits | EV down | Width | Peak κ |"
        yield "|---|---|---:|---:|---:|---:|---:|"
        for row in data["selection"][key]:
            p = row["proxy"]
            yield (f'| {row["code"]} | {row["label"]} | {row["ratio"]:.5f} | {p["exact"]} | '
                   f'{p["headroom"]:.3f} | {p["width"]:.2%} | {p["curvature"]:.2f} |')
        yield ""


def attach_transport(data, transport):
    """Keep the frozen-setting comparison outside both selection stages."""
    if (any(data[k] != transport[k] for k in ("reference", "chart", "budget"))
            or transport["variants"]["S3"]["design"] != data["models"][S3]["effective_design"]
            or transport["variants"]["B09-004"]["design"] != data["selection"]["screens"][4]["design"]):
        raise ValueError("S3 transport does not match the B09 report")
    tables = ["", "## Identical physical settings", "",
              "These are the same 18 fitted S3 settings on the 256 chart, with no optimization. "
              "Only B09-004 also changes the fade. Expanded uses all ten range changes and the "
              "0.00125 nit floor. This separates the change in pixels from the effect on the optimizer.",
              "", "| Change | Mean holdout | Worst pair | Largest absolute XYZ change |",
              "|---|---:|---:|---:|"]
    for k, v in transport["variants"].items():
        pairs = {(r["grade"], r["weight"]) for r in v["pairs"]}
        if len(v["pairs"]) != 18 or pairs != {(g, w) for g in data["targets"] for w in run.OBJECTIVES}:
            raise ValueError("Unmatched transport fits")
        name = "0" + k + " nit" if k.startswith(".") else k
        tables.append(f'| {name} | {v["mean_pct"]["holdout"]:+.5g}% | {v["worst"]["change_pct"]:+.5g}% '
                      f'| {v["max_pixel"]["abs"]:.3g} |')
    return dict(data, transport=transport, summary=data["summary"] + "\n".join(tables) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "short", "archive", "selection", "rows", "references", "base", "transport"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    args = parser.parse_args()
    if args.base:
        run.save(args.output_dir, attach_transport(run.read(args.base), run.read(args.transport)))
        return
    short = run.read(args.short) if args.short else None
    if not args.rows:
        run.save(args.output_dir, b09_decision.confirmation(short))
        return
    selected = run.read(args.selection)
    if short is None:
        if (len(selected["screens"]) != 70 or len(selected["placements"]) != 12
                or selected["next"] != b09_search.selection(selected["placements"])):
            raise ValueError("Incomplete B09 training portfolio")
    elif selected != b09_decision.confirmation(short):
        raise ValueError("B09 confirmation does not match the shortlist")
    rows = [run.read(args.references / f"{i}.json") for i in range(2)]
    rows.extend(run.read(args.rows / f"{i}.json") for i in range(len(selected["next"])))
    data = collect(selected, rows, run.read(args.archive), b09_model.budget(2 if short is None else 4))
    if short:
        data["short"] = {k: short[k] for k in ("models", "ranking", "budget", "picks", "closest")}
        data["selection"] = short["selection"]
        data["confirmation"] = selected
    else:
        data["selection"] = selected
    data["summary"] = "\n".join(sections(data))
    run.save(args.output_dir, data)


if __name__ == "__main__":
    main()
