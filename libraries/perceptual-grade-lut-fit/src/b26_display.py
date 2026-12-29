"""Measure the frozen B26 design on seven ACES display grades."""
import argparse
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_a02, b25_audit, b25_fit, b25_replay, b26_fit, b26_model, linear, xyz


METRICS = ("fit", "holdout", "validation", "uniform_fit", "uniform_holdout", "uniform_validation")
PROFILE = ("recipe", "photo_count", "corpus_sha256", "weights_sha256")


def references(replay, validation):
    """Match the two A02 reports by grade instead of assuming an ACES row order."""
    b25_a02._expect(replay)
    if validation["code"] != replay["code"] or validation["design"] != replay["design"]:
        raise ValueError("A02 validation model changed")
    result = {}
    for row, info in zip(replay["grades"], replay["inputs"], strict=True):
        if row["mode"] != "aces":
            continue
        name = row["grade"]
        independent = validation["grades"][name]
        external = independent["inputs"]
        if (name in result or info["chart_sha256"] == external["chart_sha256"]
                or any(info[k] != external[k] for k in PROFILE)
                or any((m["grade"], m["mode"], m["objective"], m["photo_count"]) != (name, "aces", "photo", 100)
                       for m in (info, external))):
            raise ValueError("Mismatched A02 ACES inputs")
        result[name] = dict(inputs=info, validation_inputs=external, normalizer=row["normalizer"],
                            scores={k: (independent if "validation" in k else row)[k] for k in METRICS})
    if len(result) != 7:
        raise ValueError("Expected seven A02 display grades")
    return result


def compare(scores, reference):
    deltas = {}
    for k in METRICS:
        score, base = scores[k], reference[k]
        if not (0. <= score < np.inf and 0. < base < np.inf):
            raise ValueError("Expected finite scores and positive baseline MSE")
        deltas[k] = 100. * (score / base - 1.)
    return deltas


def evaluate(args):
    chosen = run.read(args.selection)["next"]
    if not chosen:
        return dict(skipped=True, selected=None, baseline=b25_a02.LABEL,
                    reason="No eligible design was selected.")
    entry, = chosen
    design = b26_fit.design(entry)
    base = references(run.read(args.a02_replay), run.read(args.a02_validation))
    placed = [info for info in entry["inputs"] if info["mode"] == "aces"]
    if placed and (len(placed) != 7 or any(ref["inputs"] not in placed for ref in base.values())):
        raise ValueError("Changed ACES training inputs after landmark placement")
    if (len(args.input) != 7 or {p.stem for p, _, _ in args.input} != set(base)
            or any(p.stem != external.stem for p, external, _ in args.input)):
        raise ValueError("Expected seven paired ACES returns")
    run.pin(0, 8)
    rows = []
    for grade, validation_grade, fit_path in args.input:
        item, ref = run.read(fit_path), base[grade.stem]
        info = ref["inputs"]
        if (item.get("unused") or item["design"] != design.fields() or item["code"] != design.key
                or item["mode"] != "aces" or tuple(item["budget"]) != b25_fit.BUDGET
                or item["inputs"] != info or item["fit"]["normalizer"] != ref["normalizer"]
                or any(info[k] != entry["inputs"][0][k] for k in (*PROFILE, "chart_sha256"))):
            raise ValueError(f"Unmatched B26 ACES fit for {grade.stem}")
        row = b25_replay.replay(design, item["fit"], "aces", args.chart, grade, args.profile, info, engine=b26_model)
        source, target, mass, external = b22_fit.inputs(
            args.validation_chart, validation_grade, args.profile, "aces", "photo", 512)
        if external != ref["validation_inputs"]:
            raise ValueError(f"Changed independent ACES return for {grade.stem}")
        theta = b25_replay.settings(design, "aces", row["unit"], engine=b26_model)
        row.update(b25_replay.errors(design, theta, "aces", source, target, mass, engine=b26_model))
        row.update(inputs=info, validation_inputs=external, a02=ref["scores"], delta=compare(row, ref["scores"]))
        rows.append(row)
    mean = {k: fmean(r["delta"][k] for r in rows) for k in METRICS}
    result = dict(skipped=False, selected=entry["variant"], code=design.key, design=design.fields(),
                  baseline=b25_a02.LABEL, grades=rows, mean=mean, budget=b25_fit.BUDGET)
    if placed:
        # Audit the invertible Grade alone, keeping the forward-only Output in the scores above.
        scene = np.vstack((xyz.load_chart(args.chart).pixels, source.pixels)) @ linear.XYZ_D65_TO_AP1.T
        result["audit"] = b25_audit.audit(design, rows, scene, engine=b26_model, regional_shape=False)
    return result


def summary(result):
    yield "# B26 · Seven ACES display grades"
    yield ""
    if result["skipped"]:
        yield f'**Skipped.** {result["reason"]}'
        return
    yield (f'**{result["code"]}** used a frozen layout. Each display grade used four '
           'fresh starts of up to 200 steps on the 256 training split with the 100-scene profile. '
           'All other measurements use the frozen winner and the same Rec.709 target mask as A02_1000.')
    yield ""
    yield ("Each entry is the percentage change in perceptual MSE relative to A02_1000 on that grade. "
           "Negative values favor B26. The mean gives each grade equal weight. "
           "The 512 columns use the independent chart.")
    yield ""
    yield "| Grade | Photo fit | Photo holdout | Photo 512 | Uniform fit | Uniform holdout | Uniform 512 |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for row in [*result["grades"], dict(grade="**Mean**", delta=result["mean"])]:
        yield "| " + row["grade"] + " | " + " | ".join(f'{row["delta"][k]:+.2f}%' for k in METRICS) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "chart", "profile", "validation-chart", "a02-replay", "a02-validation", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", nargs=3, required=True)
    args = parser.parse_args()
    result = evaluate(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n")


if __name__ == "__main__":
    main()
