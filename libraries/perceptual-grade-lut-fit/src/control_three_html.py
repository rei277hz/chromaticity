"""Offline comparison of lower anchor placement, spacing and start sensitivity."""
from . import control_three_anchor as study, control_toning_html as plots
from .control_html import _delta, _table, _target, _title


def _series(values, decimals=3):
    return " / ".join(f"{x:.{decimals}f}" for x in values)


def _grids(data):
    rows = []
    for key, d in data["designs"].items():
        if d.get("middle_contrast") or d["intervals"]:
            continue
        for stage, nits, j, ev in (("Tone", "nominal_tone_nits", "tone_j", "tone_ev"),
                                   ("Toning", "level_nits", "level_j", "toning_ev")):
            rows.append([_title(d).removesuffix(" · low tangent"), stage, _series(d[nits][:-2]),
                         _series(d[j][:-2]), _series(d[ev][:-2])])
    return _table(["Layout", "Stage", "Neutral nits", "Neutral J_A", "Stops from white"], rows)


def _starts(data):
    rows, sensitivity = [], []
    n = data["search"]["start_count"]
    for r in data["ranking"]:
        d = _title(data["designs"][r["design"]])
        item = r["start_comparison"]
        rows.append([d, f'{item["three_mean_delta_e"]:.3f}', f'{r["mean_delta_e"]:.3f}',
                     _delta(item["fit"]["eight_vs_three_pct"]), _delta(item["holdout"]["eight_vs_three_pct"]),
                     _delta(item["holdout"]["three_vs_baseline_pct"]), _delta(r["mean_change_pct"]["holdout"]),
                     " · ".join(map(str, item["wins"])), item["reset_wins"]])
        sensitivity.append([d, _delta(r["mean_change_pct"]["holdout"]), *map(_delta, r["omit_start_pct"])])
    table = _table(["Design", "3 ΔE", "8 ΔE", "Fit Δ", "Holdout Δ", "3 vs base", "8 vs base",
                    "Wins by start 0–7", "Reset wins"], rows)
    omitted = _table(["Design", "All", *(f"Omit {i}" for i in range(n))], sensitivity)
    return f"""<details><summary>What the five extra starts changed</summary>
<p>The original subset uses starts 0, 1 and 4. Choose each winner on training, including
exact reset. The first two changes compare eight starts with three for the same design.
The next two compare with the original two-anchor baseline at the corresponding count.
Keep the learned grids fixed throughout.</p>{table}
<h3>Leave one start out</h3><p>Reselect each design and its baseline on training.
The changes below use holdout loss.</p>{omitted}</details>"""


def _spacing(data):
    chosen = data["recommended"]
    rows = []
    for name, t in data["targets"].items():
        w = t["designs"][chosen]["winner"]
        a = w["curves"]["landmarks"]
        rows.append([f'<a href="#{name}-{chosen}">{_target(t)}</a>', _series(a["input_nits"][:-2]),
                     _series(a["source_gap_ev"]), _series(a["actual_j"][:-2]), _series(a["mapped_gap_j"]),
                     f'{w["settings"]["shadow_slope_transition"]:.2f}', f'{w["holdout"]["mean_delta_e"]:.3f}'])
    return _table(["Grade", "Source nits", "Gaps in stops", "Mapped H–K", "H–K gaps", "Transition", "Mean ΔE"], rows)


def explore(data):
    chosen = _title(data["designs"][data["recommended"]])
    rows, stocks = [], []
    for r in data["ranking"]:
        key = r["design"]
        d = data["designs"][key]
        failed = sorted(set(r["regressions"] + r["folds"]))
        status = ", ".join(_target(data["targets"][g]) for g in failed)
        if not status:
            status = "Within 1%" if r["in_band"] else "Eligible"
        counts = r["controls"]
        refs = r["reference_holdout_pct"]
        rows.append([_title(d), f'{counts["xyz"]} / {counts["aces"]}', f'{r["mean_delta_e"]:.3f}',
                     *[_delta(refs[a.key]["mean"]) for a in (study.BASELINE, study.REVISED, study.BENDS)],
                     _delta(max(r["changes_pct"][name]["holdout"] for name in data["targets"])), status])
        for stock, metrics in r["by_stock"].items():
            stocks.append([_title(d), stock, f'{metrics["mean_delta_e"]:.3f}', f'{metrics["loss"]:.3f}',
                           _delta(r["stock_change_pct"][stock]["holdout"])])
    comparison = _table(["Design", "XYZ / display", "Mean ΔE", "vs original", "vs shared 2", "vs two bends",
                         "Worst vs original", "Status or failed grades"], rows)
    stock_table = _table(["Design", "Stock", "Mean ΔE", "Squared ΔE", "Loss vs original"], stocks)
    return f"""<section><h2>Recommended model</h2><p><strong>{chosen}</strong></p>
<p>Choose the fewest sliders within 1% of the best eligible normalized holdout loss.
Allow 63 open or 70 display sliders, require all Toning screens to pass and exclude
any increase above 5% on a grade against the original two-anchor baseline.</p>
<p class="note">The three comparisons use freshly fitted references. Shared 2 sets both
lower levels to 1.121 and 35.886 nits. Two bends adds black–shadow and white–peak edits
to the original layout. Each percentage averages the eight within-grade changes in
photo-weighted squared ΔE.</p>{comparison}
<details><summary>Results by stock</summary>{stock_table}</details>{_starts(data)}</section>
<section><h2>Where the anchors landed</h2>
<p>Each row lists the levels below 203-nit white, from dark to light. The two tangent
positions share the same grid. The other layouts each learn their own locations,
including both levels of a stage that stays at two. Half stops are relative to white.</p>
{_grids(data)}<h3>Source separation in the recommended fits</h3>
<p>The gaps measure adjacent inputs and their actual mapped values. Nearly zero gaps
indicate that two anchors cover almost the same part of the curve.</p>{_spacing(data)}</section>
""" + plots.plots(data)
