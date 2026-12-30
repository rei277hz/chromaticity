"""Private report and neutral curve explorer. Never served by the blind website."""
import argparse
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

from . import alt_order_run as run, jmh_duo_report as explorer, jmh_six_model as model, jmh_six_precision


def native_peaks(models):
    """Perturb the actual native stores. Keep each measurement in its original precision."""
    from functools import partial

    import jax
    import numpy as np
    from . import jmh_shadow as sh, ok_pair

    # Use the original block length so the CPU can trace the same vector arithmetic.
    count = 65536
    records = {}
    for key, row in models.items():
        d = model.design(key)
        looks = row["probe"]["looks"]
        records[key] = {}
        for label, dtype in (("float32", np.float32), ("float64", np.float64)):
            inv = (ok_pair.compile_single(d, count)[1] if dtype == np.float32 else
                   partial(ok_pair._grade, design=d, inverse=True))
            jax.clear_caches()
            steps = np.vstack([np.eye(3), -np.eye(3)]).astype(dtype)
            cases = {}
            for name, stats in row["scene"]["safety"][label]["looks"].items():
                worst = stats["worst"]
                x = np.asarray(worst["source"], dtype=dtype)
                y = np.asarray(worst["opened"], dtype=dtype)
                around = np.where(steps != 0., np.nextafter(y, np.copysign(dtype(np.inf), steps)), y)
                batch = np.broadcast_to(y, (count, 3)).copy()
                batch[1:7] = around
                t = sh.parameters(d, looks[name]["controls"]).astype(dtype)
                recovered = np.asarray(inv(t, batch))[:7]
                np.testing.assert_array_equal(recovered[0], worst["recovered"])
                cones, relative = jmh_six_precision.cones(y[None].astype(float))
                channel = int(relative[0].argmin())
                changes = jmh_six_precision.error(x, recovered)
                cases[name] = dict(channel=channel, cone=float(cones[0, channel]),
                                   relative=float(relative[0, channel]), error=float(changes[0]),
                                   one_ulp=changes[1:].tolist(), maximum=float(changes[1:].max()))
            records[key][label] = cases
    return records




def peak_step(scene):
    return max((r["overlap"][0], name, step) for name, look in scene["looks"].items()
               for step, r in look["steps"].items())


def summary(data):
    rows = data["models"]
    replay = data["replay"]
    corpus = data["corpus"]
    lines = ["# Toe Lift 36 J · Study 006", "",
             "All designs retain the same Black Level and Toe gestures, 60 Grade controls and three Output controls.",
             "The original and Continuous shadow gain use identical controls. Both saturation continuations include "
             "the arithmetic fixes and use fresh fits.", "",
             "## Fit and finite control response", "",
             f"The displayed checks use {corpus['samples']:,} original pixels from {len(corpus['frames'])} "
             "equally weighted frames across eleven looks. Each look pools matched Small and Large changes before "
             "projection against the other slider and the two Midtones directions.", "",
             "| Design | Mean Δ vs 002 | Worst Δ | Mean Δ vs 005 | Validation | Uniform | Grade / Output hits | Overlap mean / peak | Min. energy | Result |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k, r in rows.items():
        f, s = r["fit"], r["scene"]["summary"]
        result = "Reference" if k == model.BASE else ", ".join(r["failures"]) or "Passed"
        value = replay["totals"]["validation"]["balanced"]["double"][k]
        lines.append(f"| {r['name']} | {f['mean']:+.2f}% | {f['worst']:+.2f}% | {r['versus_original']['mean']:+.2f}% | "
                     f"{value:.6f} | {r['uniform']:.4f} | {f['pressure']} / {f['output_hits']} | "
                     f"{s['mean_overlap']:.2%} / {s['max_overlap']:.2%} | {s['min_unique']:.2%} | {result} |")
    lines += ["", "Holdout changes average the nine relative grade errors. Balanced validation gives Open XYZ "
              "and the seven display grades equal group weight. Grade pressure includes blocked controls.", "",
              "| Design | Matched pairs | Highest individual overlap | Look | Direction and size | Black spill change | Above Midtones |",
              "|---|---:|---:|---|---|---:|---:|"]
    for r in rows.values():
        s = r["scene"]
        peak, look, step = peak_step(s)
        direction, size = map(int, step.split(":"))
        edit = ("Up " if direction > 0 else "Down ") + ("Small" if size == 1 else "Large")
        m = r["probe"]["summary"]
        lines.append(f"| {r['name']} | {s['matched']} | {peak:.3%} | {look} | {edit} | "
                     f"{m['black_leak']/m['raw_leak']-1:+.2%} | {m['spill']:.5g} EV |")
    lines += ["", "## Open Grade inverse", "",
              "The error is the largest channel difference divided by one plus the absolute original channel value. "
              "Both precisions materialize open AP1 between calls. Output is disabled. Native checks cover "
              f"{corpus['pixels']:,} pixels at each of the four risk looks.", "",
              "| Design | Chart float64 max | Chart float32 p99.9 | Float32 max | Chart >0.01 | Photo mass >0.01 | Native float64 max | Native float32 max | Native >0.01 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in rows.items():
        inv = replay["inverse"][k]
        large = inv["thresholds"]["0.01"]
        native = r["scene"]["safety"]
        n = native["float32"]
        lines.append(f"| {r['name']} | {replay['inverse64'][k]['maximum']:.3g} | {inv['photo_p999']:.3g} | "
                     f"{inv['maximum']:.5g} | {large['count']} | {large['photo_fraction']:.3g} | "
                     f"{native['float64']['maximum']:.3g} | {n['maximum']:.5g} | {n['thresholds']['0.01']} |")
    lines += ["", "See [precision.md](precision.md) for the mixed-precision and single-step rounding experiments.",
              "", "## Extreme signed colors before and after refitting", "",
              "Each percentage measures the original color’s share of all weighted Toe response energy in open "
              "AP1, after conversion at that boundary. Only the last two rows use refitted controls. All weights are retained. These are diagnostics.", ""]
    for split, study in data["sensitivity"].items():
        lines += [f"### {study['grade']} · {split} · index {study['index']}", "",
                  "| Intervention | Tone | Regional | Black | Toning | Global | Exposure | Largest share | Independent Toe |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, test in study["rows"].items():
            values = [test["stages"][token]["ap1"]["fraction"] for token in "TFBNSE"]
            values += [test["stages"]["E"]["ap1"]["peak_fraction"], test["independent"][1]]
            lines.append("| " + label + " | " + " | ".join("—" if v is None else f"{v:.3%}" for v in values) + " |")
        lines.append("")
    lines += ["## Sensitivity at the worst native pixel per look", "",
              "For each design and precision, the table shows the look with the largest error. The relative cone value "
              "divides its magnitude by the sum of absolute matrix terms. The last column changes one stored AP1 "
              "channel by one representable step in either direction, taking the worst of six inverse results.", "",
              "| Design | Precision | Look | Relative cone | Error | One step |",
              "|---|---|---|---:|---:|---:|"]
    for key, evidence in data["native_precision"].items():
        for precision, cases in evidence.items():
            name, peak = max(cases.items(), key=lambda pair: pair[1]["error"])
            lines.append(f"| {rows[key]['name']} | {precision} | {name} | {peak['relative']:.3g} | "
                         f"{peak['error']:.3g} | {peak['maximum']:.3g} |")
    lines.append("")
    inv = data["inventory"]
    lines += ["## Anonymous review", "", inv["unavailable"] or
              f"{inv['review_pairs']} matched pairs from {inv['review_scenes']} frames are ready for review.",
              "The photographs have no paired grading targets. The scene checks establish prevalence and "
              "control separation. A preference requires actual votes.", ""]
    return "\n".join(lines)


def diagnostics(args, data):
    out = args.output_dir / "crops"
    out.mkdir(exist_ok=True)
    body = ["<section><h2>Native pixel checks</h2>",
            "<p>These are measurements at fixed settings. Dragging the neutral curve above does not update them. "
            "Each inverse strip shows the original, the recovered image and the absolute sRGB difference amplified 8×. "
            "Each Toe strip shows the starting grade, a large lift and the same difference view.</p>"]
    for key, row in data["models"].items():
        source = args.original if key == model.BASE else args.variants
        safe = row["scene"]["safety"]
        count = safe["float32"]["thresholds"]["0.01"]
        body.append(f"<details class='action'><summary>{escape(row['name'])} · {count} inverse errors above 0.01</summary>")
        for precision, field in (("float32", "worst"), ("float64", "toe")):
            for name, entry in safe[precision]["looks"].items():
                peak = entry[field]
                if not peak:
                    continue
                crop = peak["crop"]
                path = Path(crop["file"])
                if path.parts != ("crops", path.name) or sha256((source / path).read_bytes()).hexdigest() != crop["sha256"]:
                    raise ValueError("Changed diagnostic crop")
                copyfile(source / path, out / path.name)
                x, y = peak["x"] - crop["x"], peak["y"] - crop["y"]
                role = "Toe" if field == "toe" else "Inverse"
                body.append(f"<p>{role} · {escape(name)} · {escape(peak['frame'])} · pixel ({x}, {y}) "
                            f"in each 256 px panel · displayed Δ Oklab {crop['delta']:.5g}</p>"
                            f'<img loading="lazy" style="max-width:100%" src="{escape(str(path))}" alt="{role} comparison">')
        body.append("</details>")
    return "".join(body) + "</section>"


def build(args):
    data = run.read(args.decision)
    data.update(precision=run.read(args.precision), sensitivity=run.read(args.response),
                inventory=run.read(args.inventory), screen=run.read(args.screen))
    if data["inventory"]["decision_sha256"] != sha256(args.decision.read_bytes()).hexdigest():
        raise ValueError("Blind review does not match the decision")
    data["native_precision"] = native_peaks(data["models"])
    curves = {}
    for key, row in data["models"].items():
        design = model.design(key)
        probe, scene = row["probe"], row["scene"]
        plots = {look: explorer.trace(design, sample, toe=True) for look, sample in probe["looks"].items()}
        stats = dict(photos=scene["summary"], open=scene["ap1"]["summary"], **probe["checks"])
        curves[key] = dict(label=row["name"], toe=True, looks=plots, stats=stats, fit=row["fit"],
                           summary=probe["summary"], failures=row["failures"])
    payload = dict(toe=True, reference=model.BASE, passing=data["passing"], curves=curves,
                   initial=(data["passing"] or [model.CONTINUOUS])[0], max_level=model.toe.MAX_LEVEL)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    template = args.template.read_text().replace("__SHADOW_CONTROL__", "Toe · 006")
    template = template.replace("<footer>", diagnostics(args, data) + "<footer>")
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("__DATA__", encoded))
    (out / "summary.md").write_text(summary(data))
    (out / "precision.md").write_text(jmh_six_precision.summary(data["precision"]))
    run.save(out, data, "report.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "template", "decision", "inventory", "precision", "screen", "response", "original", "variants"):
        p.add_argument("--" + name, type=Path, required=True)
    build(p.parse_args())
