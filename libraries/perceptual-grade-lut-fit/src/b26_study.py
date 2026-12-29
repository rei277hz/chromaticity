"""Combine the independent B26 analyses without re-ranking after ACES replay."""
import argparse
import json
from pathlib import Path

from . import b26_plot


def overview(report, sections):
    """Summarize the chosen settings and the tradeoffs that did not enter the rank."""
    yield "# B26 · Open XYZ results"
    yield ""
    baseline, original, *candidates = report["models"]
    if report["winner"] is None:
        yield "No design qualified. The search and regression diagnostics follow."
        return
    winner, = (r for r in candidates if r["name"] == report["winner"])
    yield (f'**{winner["name"]}** uses {winner["count"]} Grade sliders and reduces photo-weighted UCS MSE '
           f'by at least {-winner["worst"]:.2f}% across the four comparisons with A02_1000. '
           f'The mean reduction is {-winner["mean"]:.2f}%. The production models have not changed.')
    yield ""
    if winner["design"]["law"] == "precision":
        yield ("This is the original B25 pixel pipeline with continuous landmarks placed for the two open "
               "grades. No new saturation control was needed. Squaring the optimizer coordinate before log "
               "decoding Neutral Protection gives more resolution near the lower end and moves the response "
               "penalty to a different physical value. It leaves the Warp range and neutral reset unchanged.")
        yield ""
    yield "| Grade | Split | A02_1000 | B25 | Selected | Photo change | Uniform change |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for name, row in winner["grades"].items():
        for key in ("holdout", "validation"):
            deltas = winner["delta"][name]
            yield (f'| {name} | {key} | {baseline["grades"][name][key]:.5f} | '
                   f'{original["grades"][name][key]:.5f} | {row[key]:.5f} | {deltas[key]:+.2f}% | '
                   f'{deltas["uniform_" + key]:+.2f}% |')
    yield ""
    yield ("Both changes are relative to A02_1000 on the same grade and split. Only photographic weights "
           "determine the ranking. Uniform changes show how the result differs when all chart pixels "
           "count equally.")
    yield ""
    group = "AP1 nonnegative yellow · J_A 50–80"
    focus = sections["confirm"]["grades"]["ev0-rgc-8547"]["splits"]["holdout"]["focus"]
    for r in focus:
        if r["label"] == group:
            yield (f'On 8547 holdout, yellows with nonnegative AP1 and pre-saturation J_A from 50 to 80 '
                   f'carry {100 * r["mass"]:.2f}% of the weight. Their contribution to the total gap changes '
                   f'from {r["b25"]["percent"]:+.2f} to {r["winner"]["percent"]:+.2f} percentage points. '
                   'The attribution tables below include the separate control-domain and penalty experiments.')
            yield ""
    yield "## Repeatability across the four exposure starts"
    yield ""
    yield ("Each count gives the number of starts that beat the training-selected A02_1000 settings on "
           "both evaluation charts for that grade. Only designs with four wins for their selected settings "
           "appear here. The counts and ACES results do not change the selection.")
    yield ""
    yield "| Design | 5219 | 8547 | Worst change | Grade checks |"
    yield "|---|---:|---:|---:|---|"
    for row in candidates:
        if row["wins"] != 4:
            continue
        counts = []
        for g, data in row["grades"].items():
            ref = baseline["grades"][g]
            counts.append(sum(all(t[k] < ref[k] for k in ("holdout", "validation")) for t in data["trials"]))
        status = "Pass" if row["eligible"] else "Excluded"
        yield f'| {row["name"]} | {counts[0]} / 4 | {counts[1]} / 4 | {row["worst"]:+.2f}% | {status} |'
    yield ""
    mean = sections["display"]["mean"]
    yield (f'The seven ACES grades give a separate mean change of {mean["holdout"]:+.2f}% on holdout and '
           f'{mean["validation"]:+.2f}% on the independent chart. The Open XYZ selection was already frozen.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", nargs=3, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sections = {key: json.loads(Path(path).read_text()) for key, path, _ in args.section}
    report = sections.pop("search")
    selected = report["winner"]
    confirm, display = sections["confirm"], sections["display"]
    if (confirm["winner"] != selected or confirm["skipped"] != (selected is None)
            or display["skipped"] != (selected is None)
            or selected and display["selected"] != report["next"][0]["variant"]):
        raise ValueError("Open XYZ and follow-up reports disagree")
    if sections["attribution"]["baseline"] != report["baseline"]:
        raise ValueError("Attribution and search disagree on baseline")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(dict(report, **sections), allow_nan=False) + "\n")
    (out / "comparison.html").write_text(b26_plot.html(report), encoding="utf-8")
    bodies = ["\n".join(overview(report, sections))]
    bodies.extend(Path(path).read_text(encoding="utf-8") for _, _, path in args.section)
    (out / "summary.md").write_text("\n\n".join(bodies), encoding="utf-8")


if __name__ == "__main__":
    main()
