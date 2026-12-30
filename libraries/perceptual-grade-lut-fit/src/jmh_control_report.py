"""Labeled JMh control explorer. No assignments or subjective votes enter this artifact."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
from statistics import mean, median

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:3])

import numpy as np
from . import jmh_control_study as study, jmh_controls as mc


def compare(decision, check, scenes):
    """Compare leakage on the same feasible edits, including every start that permits only one sign."""
    keys = ("current", decision["fixed"], decision["coupled"])
    models = decision["models"]
    grades = tuple(check["replay"]["grades"])
    if (len(grades) != 9 or len(scenes["frames"]) != 18 or len(models) != len(mc.IDS)
            or [m["id"] for m in scenes["models"]] != list(keys)):
        raise ValueError("Mismatched JMh study inputs")
    result = {}
    for k in keys:
        result[k] = dict(
            common=[], reverse=[], photo={s: mean(g[k]["unique"] for g in rows.values())
                                          for s, rows in check["confirmation"].items()})
    probes = {}
    # Input-domain diagnostics deliberately use the same input for all variants, including the fitted knots.
    ev = np.arange(-16., -3., 1. / 16.)
    j = mc.neutral(203. * np.exp2(ev))
    for grade, v in decision["settings"].items():
        base = mc.curve(v)
        original = study.tone(j, base)
        probes[grade] = dict(input=ev.tolist(), output=np.log2(mc.nits(original) / 203.).tolist())
        if grade not in grades:
            continue
        y = np.log2(mc.nits(original) / 203.)
        above = y >= -9.
        for key in keys:
            edits = models[key]["looks"][grade]["edits"]
            for e in edits:
                if e["control"] == "brightness":
                    edited = mc.curve(study.physical(v, e["pair"]))
                    delta = (np.log2(mc.nits(study.tone(j, edited)) / 203.) - y) * np.sign(e["delta"])
                    result[key]["reverse"].append(float(np.mean(delta < -1.e-6)))
        for step in study.STEPS:
            try:
                edited = {k: mc.curve(study.physical(v, mc.matched(k, v, step))) for k in keys}
            except ValueError:
                continue
            if not above.any():
                continue
            for key in keys:
                diff = np.log2(mc.nits(study.tone(j, edited[key])) / 203.) - y
                result[key]["common"].append(float(np.mean(diff[above]**2)**.5))
    scene_changes = {k: [] for k in keys}
    for frame in scenes["frames"]:
        rows = {row["model"]: row for row in frame["rows"]}
        if rows.keys() != set(keys):
            raise ValueError("Missing JMh preview model")
        for look in scenes["looks"]:
            panel = {r["model"]: {e["delta"]: e for e in r["edits"] if e["control"] == "Toe"}
                     for r in frame["rows"] if r["look"] == look["id"]}
            for step in study.STEPS:
                if all(step in panel[k] for k in keys):
                    for k in keys:
                        scene_changes[k].append(panel[k][step]["changed"])
    for k, s in result.items():
        s.update(common_steps=len(s["common"]), common_rms=mean(s.pop("common")),
                 input_reversed=mean(s.pop("reverse")), scene_changed=median(scene_changes[k]),
                 scene_edits=len(scene_changes[k]))
    return result, probes


def markdown(d):
    rows = d["comparison"]
    models, replay = d["models"], d["check"]["replay"]
    text = ["# PG 0.1 JMh · Shadow control exploration", "",
            "The nine graded looks and all fourteen landmarks are frozen. "
            "The trial changes only how the two low Tone sliders move together.", "",
            "| Design | Isolation | Above −9 EV, matched RMS | Wrong-way Brightness¹ | Training uniqueness | Holdout | Validation | Blocked / 72 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, row in rows.items():
        m, s = models[k], models[k]["summary"]
        text.append(f'| {m["label"]} | {s["isolation"]:.2%} | {row["common_rms"]:.4f} EV | '
                    f'{row["input_reversed"]:.2%} | {s["unique"]:.2%} | {row["photo"]["holdout"]:.2%} | '
                    f'{row["photo"]["validation"]:.2%} | {s["blocked"]} |')
    text.extend(["", "¹ Fraction of the neutral input ramp from −16 to −3 EV moving against the requested "
                 "Brightness direction. The matched column measures the RMS output EV change for inputs in that "
                 "ramp initially reaching at least −9 EV. It averages the same "
                 f'{rows["current"]["common_steps"]} legal grade and Toe steps for all designs.', "",
                 "Isolation compares useful deep response with leakage in higher tones. Uniqueness measures "
                 "the weaker control’s independent response energy in the open Grade. Scores average nine looks "
                 "with equal weight. Low overlap alone does not guarantee useful control.", "",
                 "## Replay", "",
                 "| Design | Balanced holdout | Balanced validation | Float64 max inverse | Float32 photo p99.9 | "
                 "Median changed in scenes |", "|---|---:|---:|---:|---:|---:|"])
    for k, row in rows.items():
        holdout, validation = [replay["totals"][s]["balanced"]["double"][k] for s in ("holdout", "validation")]
        text.append(f'| {models[k]["label"]} | {holdout:.9f} | {validation:.9f} | '
                    f'{replay["inverse64"][k]["maximum"]:.3g} | {replay["inverse"][k]["photo_p999"]:.3g} | '
                    f'{row["scene_changed"]:.2%} |')
    text.extend(["", f'The scene column covers {rows["current"]["scene_edits"]} matched edits. It reports the '
                 "median share of pixels changing by at least 0.01 Oklab after OpenDRT. This measures edit size.",
                 "", "## Direction and range", "",
                 "At constant Toe, raising the low tangent darkens inputs below the first knot. "
                 "Testing only −9 to −3 EV would miss that reversal. That narrower test selected "
                 + " and ".join(models[k]["label"] for k in d["broad_only"].values()) + ".", "",
                 "An unavailable step is omitted from that design’s ramp measurements and charged against travel. "
                 "Crossing controls have a narrower range when the low input approaches Midtones.", "",
                 "## Unavailable edits", ""])
    for k in rows:
        for grade, look in models[k]["looks"].items():
            for control, delta in look["blocked"]:
                text.append(f'- {models[k]["label"]} · {grade} · {control} {delta:+g}')
    text += ["", "Open index.html to explore all designs, ranges and scene edits. Keep this labeled report "
             "separate from the anonymous review.", ""]
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("decision", "check", "scenes", "template", "script", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    data = args.decision.read_bytes()
    decision, check, scenes = map(json.loads, (data, args.check.read_bytes(), (args.scenes / "scenes.json").read_bytes()))
    if (decision["format"] != study.FORMAT or check["format"] != study.FORMAT
            or check["sha256"] != sha256(data).hexdigest() or scenes["decision_sha256"] != check["sha256"]):
        raise ValueError("Unmatched JMh control decision, confirmation or photographs")
    scenes.pop("candidates")
    comparison, probes = compare(decision, check, scenes)
    report = dict(decision, check=check, scenes=scenes, comparison=comparison, probes=probes)
    out = args.output_dir
    copytree(args.scenes / "scenes", out / "scenes")
    serialized = json.dumps(report, allow_nan=False, separators=(",", ":"))
    html = args.template.read_text().replace("__MATH__", args.script.read_text())
    (out / "index.html").write_text(html.replace("__REPORT__", serialized.replace("<", r"\u003c")))
    (out / "summary.md").write_text(markdown(report))
    (out / "report.json").write_text(serialized + "\n")


if __name__ == "__main__":
    main()
