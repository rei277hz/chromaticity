"""Offline comparisons for fixed rational Warp and three shadow transitions."""
from . import control_toning_html as plots
from .control_html import _table, _target, _title
from .control_three_html import _series, _spacing


def _locations(data):
    rows = []
    for entry in data["placements"]:
        for phase in ("continuous", "rounded"):
            d = entry[phase]
            rows.append([f'{d["shadow_slope_transition"]:g}', phase.title(), entry["seed"],
                         *[_series(d[group + "_" + unit]) for group in ("tone", "toning")
                           for unit in ("ev", "nits", "j")]])
    return _table(["Transition", "Placement", "Seed", "Tone EV", "Tone nits", "Tone J_A",
                   "Toning EV", "Toning nits", "Toning J_A"], rows)


def _designs(data):
    rows = []
    for r in data["ranking"]:
        key = r["design"]
        d = data["designs"][key]
        if r["folds"] or r["warp_failures"]:
            status = "Screen failed"
        elif key == data["recommended"]:
            status = "Recommended"
        else:
            status = "Within 1%" if r["in_band"] else "Eligible"
        rows.append([_title(d), _series(d["tone_ev"][:2], 1), _series(d["toning_ev"][:3], 1),
                     f'{r["mean_delta_e"]:.4f}', f'{r["mean_change_pct"]["fit"]:+.3f}%',
                     f'{r["mean_change_pct"]["holdout"]:+.3f}%',
                     f'{max(g["holdout"] for g in r["changes_pct"].values()):+.3f}%', status])
    return _table(["Design", "Tone EV", "Toning EV", "Mean ΔE", "Fit loss", "Holdout loss",
                   "Worst grade", "Status"], rows)


def _grades(data, row):
    key = row["design"]
    rows = []
    for name, target in data["targets"].items():
        base = target["designs"][data["baseline"]]["winner"]
        winner = target["designs"][key]["winner"]
        comparison = row["start_comparison"]["grades"][name]
        rows.append([f'<a href="#{name}-{key}">{_target(target)}</a>', f'{base["holdout"]["mean_delta_e"]:.4f}',
                     f'{winner["holdout"]["mean_delta_e"]:.4f}', f'{winner["holdout"]["p95_delta_e"]:.4f}',
                     f'{row["changes_pct"][name]["holdout"]:+.3f}%', f'{comparison["holdout"]:+.3f}%',
                     f'{winner["settings"]["warp_neutral_protection"]:.3f}',
                     "Reset" if winner["start"] is None else winner["start"]])
    return _table(["Grade", "Reference ΔE", "Mean ΔE", "P95 ΔE", "Loss vs reference", "Loss vs 32 starts",
                   "Neutral Protection", "Start"], rows)


def _starts(data):
    rows = []
    for row in data["ranking"]:
        s = row["start_comparison"]
        rows.append([_title(data["designs"][row["design"]]), s["local"], s["wide"], s["reset"],
                     sum(s["wins"][32:]), f'{s["fit"]:+.3f}%', f'{s["holdout"]:+.3f}%', s["improved"],
                     row["termination"].get("iteration limit", 0),
                     row["termination"].get("no certified descent step accepted", 0),
                     f'{min(row["omit_start_pct"]):+.3f}%', f'{max(row["omit_start_pct"]):+.3f}%'])
    return _table(["Design", "Local", "Wide", "Reset", "New starts", "Fit loss", "Holdout loss",
                   "Grades improved", "At cap", "Stalled", "Omit one · min", "Omit one · max"], rows)


def explore(data):
    key = data["recommended"]
    chosen = data["designs"][key]
    row = next(r for r in data["ranking"] if r["design"] == key)
    search = data["search"]
    return f"""<section id="refinement"><h2>Recommended anchors</h2>
<p><strong>{_title(chosen)}</strong> · Mean ΔE {row["mean_delta_e"]:.4f} · Holdout loss
{row["mean_change_pct"]["holdout"]:+.3f}% against the reference. Stops use 203-nit white.
Shadow Contrast stays at the lowest Tone destination. Each grade fits its own source nits.</p>
{_designs(data)}
<p>The reference uses −8 / −2.5 EV for Tone, −6.5 / −3.5 / −2 EV for Toning and 60 J_A.
The lowest mean relative loss among designs passing both Warp and Toning screens wins.
The 1% band shows close alternatives. The same eight grades informed the choice.</p>
<h3>Continuous search and nearest half stops</h3>
<p>At each fixed transition, {search["placement_seeds"]} seeds optimize five shared anchors for up to
{search["placement_steps"]} iterations using training colors and frozen reference Linear and Warp.
Only rounded layouts receive independent full fits. Identical layouts at the same transition share a fit.</p>
{_locations(data)}
<h3>Holdout results by grade</h3>{_grades(data, row)}
<details><summary>Source nits and mapped positions</summary>{_spacing(data)}</details>
<h3>32 versus 64 starts</h3>
<p>Scaled L-BFGS · {search["max_iterations"]} steps maximum · {sum(search["termination"].values()):,} starts.
The 32-start subset uses the original 16 local and 16 wide starts at the same budget.
Starts 32–63 add 32 local draws. Loss changes compare each design against its own subset.
The last two columns omit each start from both the design and the reference, then reselect on training.</p>
{_starts(data)}</section>""" + plots.plots(data)
