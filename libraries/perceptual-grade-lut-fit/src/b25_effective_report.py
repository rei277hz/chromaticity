"""Publish the measured A02 response and paired frozen replays."""
import argparse
import json
from pathlib import Path

from . import b25_effective_plot


NAMES = {
    "a02": "A02_1000", "b25": "Original B25", "lgg": "B25 LGG",
    "no_contrast": "Contrast off", "no_gain": "Gain off", "no_compression": "Compression off",
    "no_slope": "Compression Slope zero", "no_follow": "Color Follows Contrast off",
    "no_global": "Contrast, Gain and Compression off",
    "exact_fixed": "Exact saturation, fixed J_A", "projected": "One curve, A02 lightness",
    "projected_fixed": "One curve, fixed J_A",
}
SPLITS = ("holdout", "validation")


def collect(rows):
    if tuple(r["grade"] for r in rows) != ("ev0-rgc-5219", "ev0-rgc-8547"):
        raise ValueError("Expected both open grades in training order")
    for key in ("inputs", "validation_inputs"):
        for field in ("chart_sha256", "recipe", "weights_sha256", "corpus_sha256"):
            if rows[0][key][field] != rows[1][key][field]:
                raise ValueError("Cross-grade input mismatch")
    return dict(baseline="A02_1000", grades={r["grade"]: r for r in rows})


def _sample(grade, ja, q, key="output", name="a02"):
    curve, = (c for c in grade["curves"] if c["ja"] == ja)
    return curve["series"][name][key][curve["input"].index(q)]


def _breakdown(split):
    base = split["total"]["a02"]["mse"]
    b25 = split["total"]["b25"]
    return [100. * b25[k] / base for k in ("delta_lightness", "delta_chromatic")]


def _group(split, condition):
    subset = [row for row in split["joint"] if condition(row)]
    return sum(row["mass"] for row in subset), sum(row["scores"]["b25"]["percent"] for row in subset)


def summary(result):
    rows = list(result["grades"].values())
    yield "# What A02_1000 does to saturation"
    yield ""
    yield ("[Explore the curves and error contributions](saturation.html) or [inspect the data](result.json). "
           "Both open XYZ grades use the tracked 100-scene photo weights and training-selected controls. "
           "The charts show what each global stage does to the same colors after Toning, before Warp exposure. "
           "The scores include each model’s full pipeline.")
    yield ""
    first, grade = rows
    below = grade["holdout"]["bins"]["onset"][0]
    gap = grade["holdout"]["total"]["b25"]["percent"]
    validation = grade["validation"]["total"]["b25"]["percent"]
    _, dark = _group(grade["validation"], lambda r: r["ja_bin"] == 0 and r["q_bin"] >= 3)
    yield (f'**On 8547, original B25 changes error by {gap:+.2f}% on the holdout and {validation:+.2f}% '
           f'on the independent chart.** Lower is better. On the holdout the {below["mass"]:.2%} of weight '
           f'where A02 compression is inactive contributes {below["scores"]["b25"]["percent"]:+.2f} '
           f'percentage points. On the independent chart dark, highly saturated colors alone contribute '
           f'{dark:+.2f} points.')
    if all(first[s]["total"][k]["percent"] < 0. for s in SPLITS for k in ("b25", "lgg")):
        yield "On 5219 both B25 models beat A02 on both charts."
    yield ""
    yield "## Where compression actually begins"
    yield ""
    yield ("The saturation axis is `q = C / hypot(C, k × J_A)`, where C is chroma and k ≈ 0.45465. Black has q = 0. "
           "A02 applies Contrast around q = 0.5, scales chroma by 2 raised to the Gain in stops and then applies "
           "the shoulder. The Knee is measured after those first two operations. Input onset reverses both. "
           "The active percentages refer to incoming photographic weight above that onset.")
    yield ""
    yield "| Grade | Contrast | Gain (stops) | √Strength | Knee | Slope | Follow | Input onset | Active 256 | Active 512 |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for row in rows:
        c = row["controls"]
        yield (f'| {row["grade"]} | {c["saturation_contrast"]:.4f} | {c["saturation_stops"]:+.4f} | '
               f'{c["sqrt_chroma_compression_strength"]:.4f} | {c["saturation_knee"]:.4f} | '
               f'{c["compression_slope"]:+.4f} | {c["color_follows_contrast"]:+.4f} | **{row["onset"]:.4f}** | '
               f'{row["holdout"]["bins"]["onset"][1]["mass"]:.2%} | {row["validation"]["bins"]["onset"][1]["mass"]:.2%} |')
    yield ""
    yield ("On the compression path, x is the excess chroma beyond the knee intersection. "
           "The shoulder maps it to `x / (1 + √Strength × √(x / 100))²`. "
           "At fixed q, higher lightness gives larger absolute chroma. The shoulder therefore depends on "
           "lightness even with Slope at zero. Slope additionally lets compression move signed J_A. "
           "The tables sample the model across its range. High lightness is rare on 8547.")
    yield ""
    yield "| Grade | Input q | Output at J_A 20 | At 50 | At 100 | At 200 | ΔJ_A at 100 |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for row in rows:
        for q in (.1, .25, .5, .7, .9):
            values = " | ".join(f"{_sample(row, j, q):.4f}" for j in (20., 50., 100., 200.))
            yield f'| {row["grade"]} | {q:g} | {values} | {_sample(row, 100., q, "delta_ja"):+.3f} |'
    yield ""
    yield ("Chroma gain measures C′ / C. Its A02 neutral limit is `2^Gain / Contrast`. "
           f'At J_A = 50, near-neutral chroma scales by {_sample(first, 50., 0., "gain"):.3f}× on 5219 '
           f'and {_sample(grade, 50., 0., "gain"):.3f}× on 8547. On 8547 the gain reaches '
           f'{_sample(grade, 50., .7, "gain"):.3f}× at q = 0.7 and {_sample(grade, 50., .99, "gain"):.3f}× at q = 0.99.')
    yield ""
    yield "| Grade at J_A = 50 | Global stage | Near neutral | q = 0.25 | q = 0.5 | q = 0.7 | q = 0.9 | q = 0.99 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for row in rows:
        for name in ("a02", "b25", "lgg"):
            values = " | ".join(f'{_sample(row, 50., q, "gain", name):.3f}×' for q in (0., .25, .5, .7, .9, .99))
            yield f'| {row["grade"]} | {NAMES[name]} | {values} |'
    yield ""
    yield "## Frozen replay"
    yield ""
    yield ("Each cell gives the change in weighted mean squared perceptual error from native A02 on the same chart. "
           "Lower is better. The 256 column is held out. The 512 column uses the whole independent chart. "
           "Disabling one control measures sensitivity to that edit with the others frozen. "
           "Those changes interact and cannot be summed or interpreted as the benefit after refitting.")
    yield ""
    yield "| Replay | 5219 · 256 | 5219 · 512 | 8547 · 256 | 8547 · 512 |"
    yield "|---|---:|---:|---:|---:|"
    for key, label in NAMES.items():
        values = " | ".join(f'{row[s]["total"][key]["percent"]:+.2f}%' for row in rows for s in SPLITS)
        yield f"| {label} | {values} |"
    yield ""
    yield ("The single curve is a photo-weighted monotone approximation to A02 output q given input q, "
           "estimated on each grade’s 256 training split. It sees neither targets nor evaluation samples. "
           "It minimizes saturation error. It can have flat stretches, and its final score places no bound on "
           "how well a curve optimized for perceptual error could perform. "
           "A02 lightness keeps compression’s exact J_A displacement. Fixed J_A retains the incoming J_A and "
           "rescales chroma to preserve the specified q. At exactly zero J_A, q cannot specify nonzero chroma, "
           "so the diagnostic retains native compressed chroma there.")
    yield ""
    yield ("Color Follows Contrast acts earlier, with Tone. Follow RMS below measures how disabling it changes "
           "the input to global Saturation after Black and Toning. Projection RMS measures the residual in output q. "
           "The last three columns show the share of each model’s own incoming photographic weight below q = 0.15.")
    yield ""
    yield "| Grade | Chart | Follow RMS q | Follow RMS J_A | Compression RMS J_A | Projection RMS q | A02 | B25 | LGG |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for row in rows:
        for s in SPLITS:
            e = row[s]["effects"]
            coverage = row[s]["native_coverage"]
            values = " | ".join(f'{sum(coverage[k]["mass"][:coverage[k]["bins"].index(.15)]):.2%}'
                                for k in ("a02", "b25", "lgg"))
            yield (f'| {row["grade"]} | {s} | {e["follow_rms_q"]:.5f} | {e["follow_rms_ja"]:.4f} | '
                   f'{e["compression_rms_ja"]:.4f} | {e["projection_rms_q"]:.5f} | {values} |')
    yield ""
    yield "## Where 8547 differs across charts"
    yield ""
    yield ("All bins use A02’s original incoming coordinates so they refer to identical samples in each comparison. "
           "Contributions are percentage points of total A02 error. Positive values favor A02. "
           "Add only disjoint regions. Chromatic error includes hue as well as chroma.")
    yield ""
    yield "| Chart | A02 compression | Weight | B25 Δ | LGG Δ | Contrast off | Gain off | Compression off | Follow off |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for s in SPLITS:
        for group in grade[s]["bins"]["onset"]:
            values = " | ".join(f'{group["scores"][k]["percent"]:+.2f}'
                                for k in ("b25", "lgg", "no_contrast", "no_gain", "no_compression", "no_follow"))
            yield f'| {s} | {group["label"]} | {group["mass"]:.2%} | {values} |'
    yield ""
    if all(low["scores"]["lgg"]["percent"] > 0. > high["scores"]["lgg"]["percent"]
           for low, high in (grade[s]["bins"]["onset"] for s in SPLITS)):
        yield "On both charts LGG beats A02 above the onset and loses below it."
    yield (f'Disabling Follow contributes {below["scores"]["no_follow"]["percent"]:+.2f} points below the '
           "onset on the holdout. The frozen upstream settings put different colors at "
           "the entrance of each global stage, so copying the A02 curve into a different fit could miss this group.")
    yield ""
    yield "| Chart | B25 lightness | B25 chromatic | Total | After excluding 100 largest absolute paired contributions |"
    yield "|---|---:|---:|---:|---:|"
    for s in SPLITS:
        split = grade[s]
        light, color = _breakdown(split)
        rest = split["tails"]["b25"]["top_100"]["remaining_percent"]
        yield f'| {s} | {light:+.2f} | {color:+.2f} | {light + color:+.2f} | {rest:+.2f}% |'
    yield ""
    yield "| 8547 region | Weight 256 | B25 Δ 256 | Weight 512 | B25 Δ 512 |"
    yield "|---|---:|---:|---:|---:|"
    for label, condition in (
            ("q < 0.25", lambda r: r["q_bin"] == 0),
            ("0.25 ≤ q < 0.7", lambda r: r["q_bin"] in (1, 2)),
            ("q ≥ 0.7", lambda r: r["q_bin"] >= 3),
            ("J_A < 25 and q ≥ 0.7", lambda r: r["ja_bin"] == 0 and r["q_bin"] >= 3),
            ("50 ≤ J_A < 80", lambda r: r["ja_bin"] == 2),
            ("50 ≤ J_A < 80 and yellow", lambda r: r["ja_bin"] == 2 and r["hue"] == "Yellow"),
            ("Yellow sector", lambda r: r["hue"] == "Yellow")):
        values = " | ".join(f"{mass:.2%} | {change:+.2f}" for mass, change in
                            (_group(grade[s], condition) for s in SPLITS))
        yield f"| {label} | {values} |"
    yield ""
    yield "| Largest joint contributions on 8547 | Chart | Weight | B25 Δ |"
    yield "|---|---|---:|---:|"
    for s in SPLITS:
        for group in sorted(grade[s]["joint"], key=lambda v: abs(v["scores"]["b25"]["delta"]), reverse=True)[:5]:
            yield f'| {group["label"]} | {s} | {group["mass"]:.2%} | {group["scores"]["b25"]["percent"]:+.2f} |'
    yield ""
    yield "## What to test in unified Saturation"
    yield ""
    if all(row["holdout"]["total"]["projected_fixed"]["percent"] > 0. >
           row["validation"]["total"]["projected_fixed"]["percent"] for row in rows):
        yield ("The single curve with fixed J_A worsens both holdouts and improves both 512 scores. "
               "The data support checking both charts before choosing whether a single curve is sufficient.")
        yield ""
    yield ("1. **Set the gain near neutral independently.** Preserve exact gray. Check that a design can "
           "both boost muted colors like 5219 and strongly suppress them like 8547.")
    yield ("2. **Shape the middle independently of the ends.** For 8547, allow chroma gain to rise "
           "through the middle and then fall while output chroma continues increasing. "
           "Inspect the yellow sector at J_A 50–80 on both charts.")
    yield ("3. **Taper high chroma.** Compare a q-only taper with one driven by absolute chroma. "
           "Check dark, highly saturated colors separately. Keep the open Grade strictly increasing "
           "and unbounded in chroma with an algebraic inverse. A02’s bounded shoulder limits inverse coverage.")
    yield ""
    yield ("Start with signed J_A fixed. Retaining the exact A02 output q while removing its J_A displacement "
           "costs relatively little compared with removing compression entirely. Study the interaction with "
           "Tone and Follow separately before adding another slider. These two frozen winners motivate three "
           "control roles. They cannot establish an optimal control count or predict a refitted design’s score.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = collect([json.loads(path.read_text()) for path in args.grade])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (args.output_dir / "summary.md").write_text("\n".join(summary(report)) + "\n")
    (args.output_dir / "saturation.html").write_text(b25_effective_plot.html(report))


if __name__ == "__main__":
    main()
