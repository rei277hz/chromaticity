"""Offline tables specific to the Shadow Contrast study."""
from html import escape

from . import control_landmarks as model, control_toning_html as plots
from .control_html import _delta, _table, _target, _title


BENDS = ("Black–Shadow", "Shadow–Midtone", "Midtone–White", "White–Peak")
LAYOUTS = {"original": "Original", "tone": "Tone only", "toning": "Toning only",
           "shared": "Shared", "independent": "Independent", "tone3": "Tone 3 · Toning 2",
           "toning3": "Tone 2 · Toning 3", "shared3": "Shared 3"}


def label(d):
    parts = [LAYOUTS[d.layout] + (" ½ EV" if d.rounded else "")]
    if d.extra_tone is not None:
        parts.append("middle tangent" if d.middle_contrast else "low tangent")
    if not d.free:
        parts.append("fixed 60")
    if d.probe:
        parts.append("six rises")
    parts.extend(BENDS[i] for i in d.intervals)
    for i in d.omit:
        parts.append("no " + d.names()[i].replace("_", " "))
    return " · ".join(parts)


def _pair(values):
    return " / ".join(f"{x:.3f}" for x in values[:2])


def explore(data):
    designs = data["designs"]
    ranking = {row["design"]: row for row in data["ranking"]}
    base = ranking[data["baseline"]]
    preferred = ranking[data["recommended"]]
    rows, locations, sensitivity, omissions = [], [], [], []
    for caption, field in (("Recommended", "recommended"), ("Best eligible", "best_practical"),
                           ("Lowest overall", "best"), ("Free baseline", "baseline")):
        key = data[field]
        r = ranking[key]
        controls = r["controls"]
        rows.append([caption, _title(designs[key]), f"{controls['xyz']} / {controls['aces']}",
                     f"{r['mean_delta_e']:.3f}", _delta(r["mean_change_pct"]["holdout"]),
                     _delta(max(c["holdout"] for c in r["changes_pct"].values()))])
    summary = _table(["Choice", "Locations and edits", "XYZ / display", "Mean ΔE", "Loss Δ", "Worst grade Δ"], rows)
    for key, row in ranking.items():
        d = designs[key]
        title = _title(d)
        if not (d["intervals"] or d["probe"] or d["omit"]) and d["free"]:
            locations.append([title, _pair(d["nominal_tone_nits"]), _pair(d["level_nits"]),
                              _pair(d["tone_pair"]), _pair(d["toning_pair"]),
                              _delta(row["mean_change_pct"]["fit"]), _delta(row["mean_change_pct"]["holdout"])])
        status = "Within 1%" if row["in_band"] else "Eligible"
        if not row["practical"]:
            status = "Reference" if not d["free"] else "Capacity probe"
        elif row["regressions"] or row["folds"]:
            status = "Excluded"
        failures = ", ".join(_target(data["targets"][k]) for k in sorted(set(row["regressions"] + row["folds"])))
        check = row["reference_holdout_pct"]
        sensitivity.append([title, status, failures or "—", sum(row["bound_hits"].values()),
                            _delta(row["mean_change_pct"]["holdout"]), *map(_delta, row["omit_start_pct"]),
                            _delta(check["mean"]), _delta(max(check["grades"].values()))])
    anchors = _table(["Layout", "Tone nits", "Toning nits", "Tone J_A", "Toning J_A", "Fit Δ", "Holdout Δ"], locations)
    stability = _table(["Design", "Status", "Failed grade", "Limit hits", "All starts", "Omit 0", "Omit 1", "Omit 2",
                        "Better fit Δ", "Better fit worst Δ"], sensitivity)
    for item in data["removals"]:
        omissions.append([_title(designs[item["parent"]]), escape(item["control"].replace("_", " ")),
                          _delta(item["fit"]["mean"]), _delta(item["holdout"]["mean"])])
    ablation = _table(["Training finalist", "Fixed at reset", "Fit Δ", "Holdout Δ"], omissions)
    transitions = []
    mapping = []
    fallback = []
    for grade, t in data["targets"].items():
        if data["reference_by_grade"][grade] == model.FIXED.key:
            fallback.append(_target(t))
        levels = [t["designs"][k]["winner"]["curves"]["landmarks"]
                  for k in (data["baseline"], data["recommended"])]
        mapping.append([_target(t), *[_pair(a[field]) for a in levels for field in ("input_nits", "actual_j")]])
        fixed = t["designs"][model.FIXED.key]["winner"]["holdout"]
        original = t["designs"][data["baseline"]]["winner"]["holdout"]
        chosen = t["designs"][data["recommended"]]["winner"]["holdout"]
        ref = base["transition"][grade]
        trial = preferred["transition"][grade]
        transitions.append([f'<a href="#{grade}-{data["recommended"]}">{_target(t)}</a>',
                            _delta(100. * (original["loss"] / fixed["loss"] - 1.)),
                            f"{ref['j']:.2f}", f"{trial['j']:.2f}", f"{trial['slope']:+.3f}",
                            _delta(trial["frozen_60_pct"]), f"{original['mean_delta_e']:.3f}",
                            f"{chosen['mean_delta_e']:.3f}", _delta(preferred["changes_pct"][grade]["holdout"])])
    table = _table(["Grade", "Free vs 60 Δ", "Base J", "Chosen J", "Chosen slope", "Freeze at 60 Δ",
                    "Base ΔE", "Chosen ΔE", "Chosen loss Δ"], transitions)
    sources = _table(["Grade", "Base source nits", "Base mapped H–K", "Chosen source nits", "Chosen mapped H–K"],
                     mapping)
    free_change = data["factors"]["Free Shadow Slope Transition"]["summary"]["holdout"]["mean_winner_pct"]
    return f"""<section><h2>Practical control set</h2>{summary}
<p>Start with Shadow Contrast and 60 open or 67 display controls. Allow up to two more.
Choose the fewest within 1% of the lowest eligible normalized loss, with a passing Toning
screen and no grade over 5% worse than the free baseline. The temporary transition adds
one fit variable per grade and stays outside the control count.</p>
<p class="note">The four local edits bend the curve between adjacent nominal destinations.
Positive settings give more of that interval’s rise to the lower half. The two halves have
equal rise at zero and a 2 to 1 ratio at +1 stop. The six-rise probe independently normalizes
the intervals below and above nominal white.</p>
<details><summary>Refit after removing individual controls</summary>
<p>Each row compares a reduced fit with the full training finalist. Positive values indicate
that the omitted control improved the fit.</p>{ablation}</details>
<details><summary>Eligibility and sensitivity to each start</summary>
<p>Leave one start out of each fit and its baseline, reselect on training colors and compare
on holdout. The list of designs stays fixed.</p>
<p>The last two columns compare holdout loss against whichever original fit scored better
on training for each grade. This checks how local minima affect the average and worst grade.
Grades where fixed 60 won on training include {", ".join(fallback) or "none"}.</p>{stability}</details></section>
<section><h2>Shadow Slope Transition</h2>
<p>Freeing the transition changed normalized holdout loss by {free_change:+.2f}% on the original layout.
The first column of changes compares two full refits. Freeze at 60 moves only the chosen
transition, leaving every other setting unchanged. J is the transition in |J_A| units.</p>
{table}<p class="note">Grade links open the recommended settings and fitted charts.
The plots below let you change the transition for any fit.</p></section>
<section><h2>Where the two lower anchors go</h2>{anchors}
<p>The two numbers in each cell are shadows and midtones. The Tone locations also set
the reset source nits and the position of Shadow Contrast. Toning uses post-lift |J_A|.
Each layout uses the same locations across all grades. The ½ EV rows use nearby half-stop
values relative to 203 nits. White and peak retain their nominal locations.</p>
<details open><summary>Fitted source nits and actual mapping</summary>
<p>The source sliders can move separately for each grade. Compare the resulting H–K values
at those two inputs with the nominal Tone destinations above. A small gap means the
two inputs map to nearly the same brightness.</p>{sources}</details></section>
""" + plots.plots(data)
