"""Offline, labeled report for the joint JMh controls. The review key and votes stay separate."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import numpy as np
from . import jmh_control_study as study, jmh_controls as mc, jmh_joint as joint


def probes(settings):
    """Supply independent output samples to check the browser plot for each starting look."""
    inputs = np.arange(-16., .01, .125)
    lightness = mc.neutral(study.REFERENCE * np.exp2(inputs))
    return {look: dict(input=inputs.tolist(), output=np.log2(
        mc.nits(study.tone(lightness, mc.curve(values))) / study.REFERENCE).tolist())
            for look, values in settings.items()}


def tables(d):
    models = d["models"]
    names = {k: r["label"] for k, r in (d["references"] | models).items()}
    status = {k: "Reference" for k in d["references"]}
    for k, row in models.items():
        chosen = [name.title() for name, pair in d["finalists"].items() if k in pair]
        if k in d["front"]:
            chosen.insert(0, "Front")
        status[k] = ", ".join(chosen) or ", ".join(row["failures"]) or "Passed"
    ranked = list(dict.fromkeys(k for pair in d["finalists"].values() for k in pair))
    ranked.extend(k for k in sorted(models, key=lambda k: bool(models[k]["failures"])) if k not in ranked)
    screening = [["Design", "Result", "Blocked", "Weak", "Wrong", "Progression failures", "Isolation",
                  "Above Midtones (EV)", "Brightness RMS (EV)", "Toe RMS (EV)", "Overlap", "Unique",
                  "Brightness travel", "Toe travel"]]
    for k in [*d["references"], *ranked]:
        model = models[k] if k in models else d["references"][k]
        row = model["summary"]
        travel = [row[c + "_travel"] for c in ("brightness", "toe")]
        screening.append([names[k], status[k], row["blocked"], row["weak"], row["wrong"], row["progression"],
                          f'{row["isolation"]:.2%}', f'{row["spill"]:.5f}', f'{row["brightness_rms"]:.4f}',
                          f'{row["toe_rms"]:.4f}', f'{row["overlap"]:.2%}', f'{row["unique"]:.2%}',
                          *[f"{t[0]:.3f} – {t[1]:.3f}" if t else "—" for t in travel]])

    replay = d["check"]["replay"]
    checked = [["Design", "Holdout", "Validation", "Holdout unique", "Validation unique",
                "Float64 max inverse", "Float32 photo p99.9"]]
    for key, inverse in replay["inverse64"].items():
        unique = [mean(grade[key]["unique"] for grade in d["check"]["confirmation"][split].values())
                  for split in ("holdout", "validation")]
        checked.append([names[key], *[f'{replay["totals"][s]["balanced"]["double"][key]:.9f}'
                                      for s in ("holdout", "validation")],
                        *[f"{fraction:.2%}" for fraction in unique],
                        f'{inverse["maximum"]:.3g}', f'{replay["inverse"][key]["photo_p999"]:.3g}'])
    photos = [["Design", "Control", "Total", "Visible", "Reversed", "Weak"]]
    for k, controls in d["scenes"]["summary"].items():
        for control, row in controls.items():
            photos.append([names[k], control.title(), *[row[f] for f in ("total", "visible", "reversed", "weak")]])
    pairs = [["Control and direction", "Rendered", "Passed JPEG", "Passed both", "Selected"]]
    for name, counts in d["inventory"]["by_control_direction"].items():
        pairs.append([name.title(), *[counts[k] for k in ("replayed", "jpeg", "eligible", "selected")]])
    return {"screen": screening, "checked": checked, "photos": photos, "pairs": pairs}


def summary(d):
    text = ["# PG 0.1 JMh · Joint shadow controls", "",
            "All nine fitted grades and all landmarks remain frozen. "
            "The study includes reset and a mixed look, with 88 attempted edits per design.", ""]
    for name, pair in d["finalists"].items():
        labels = [d["models"][k]["label"] for k in pair]
        text.append(f'- **{name.title()}** · ' + (" vs ".join(labels) if len(labels) == 2 else "No qualifying pair"))
    for title, key in (("Elimination", "screen"), ("Frozen Grade replay", "checked"),
                       ("Individual JPEG edits", "photos"), ("Blind comparison pairs", "pairs")):
        header, *rows = d["tables"][key]
        text.extend(["", "## " + title, ""])
        if not rows:
            text.append("No comparisons qualified.")
            continue
        text.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for row in rows:
            text.append("| " + " | ".join(str(v).replace("|", r"\|") for v in row) + " |")
    text += ["", "Each pair must pass both on the delivered JPEGs and before 8-bit rounding. "
             "Selection is capped at nine pairs per control and direction.", ""]
    return "\n".join(text)


def compile_report(decision, check, scenes, inventory):
    d = json.loads(decision)
    if (d["format"] != "jmh-joint-002" or check["format"] != d["format"]
            or sha256(decision).hexdigest() != check["sha256"] or check["sha256"] != scenes["decision_sha256"]
            or inventory["decision_sha256"] != check["sha256"]
            or d["models"].keys() != set(joint.IDS) or len(d["settings"]) != 11):
        raise ValueError("Inconsistent joint controls decision, confirmation or photographs")
    for pair in d["finalists"].values():
        if len(set(pair)) != len(pair) or any(d["models"][k]["failures"] for k in pair):
            raise ValueError("Duplicate or disqualified finalists")
    report = dict(d, check=check, scenes={"summary": scenes["summary"]}, inventory=inventory,
                  probes=probes(d["settings"]))
    report["tables"] = tables(report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("decision", "check", "scenes", "inventory", "template", "script", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    report = compile_report(args.decision.read_bytes(), json.loads(args.check.read_bytes()),
                            json.loads(args.scenes.read_bytes()), json.loads(args.inventory.read_bytes()))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, allow_nan=False, separators=(",", ":"))
    html = args.template.read_text().replace("__MATH__", args.script.read_text())
    (out / "index.html").write_text(html.replace("__REPORT__", serialized.replace("<", r"\u003c")))
    (out / "summary.md").write_text(summary(report))
    (out / "report.json").write_text(serialized + "\n")


if __name__ == "__main__":
    main()
