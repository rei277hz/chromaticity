"""Combine independent Warp replays with per-pixel work, retaining the exact shortlist."""
import argparse
from pathlib import Path

from . import alt_order_run as run, control_toning, warp_model as model, warp_report


def collect(rows, costs, selection):
    refined = "validation_chart" in rows[0]
    if (len(rows) != (27 if refined else 67) or len(rows) != len(selection["next"])
            or len({r["chart"] for r in rows}) != 1 or len({r.get("validation_chart") for r in rows}) != 1):
        raise ValueError("Mismatched chart, validation or selection")
    designs, targets, placement = {}, {}, {}
    for row, expected in zip(rows, selection["next"], strict=True):
        d = model.Design.read(row["design"])
        prior = model.Design.read(expected)
        if (d.key in designs or d.key != prior.key or (refined or d.index == 0) and d != prior
                or row["targets"].keys() != rows[0]["targets"].keys()):
            raise ValueError("Mismatched model, layout or grade")
        designs[d.key] = d.fields()
        placement[d.key] = row["placement"]
        for grade, target in row["targets"].items():
            metadata = {k: v for k, v in target.items() if k != "values"}
            t = targets.setdefault(grade, {**metadata, "orders": {}})
            if any(t[k] != v for k, v in metadata.items()):
                raise ValueError("Mismatched validation target")
            t["orders"][d.key] = target["values"]
    data = warp_report.summarize(targets, designs, {key: costs[key] for key in designs})
    data.update(placement=placement, chart=rows[0]["chart"], validation_chart=rows[0].get("validation_chart"),
                starts=32 if refined else 8, max_iterations=750 if refined else 250)
    return data


def landmarks(data):
    lines = ["", "## Fitted design constants", "",
             "Values are in J_A except for the two Black Level join fractions and the F9 saturation pivot. "
             "Each row shares the same constants across all nine grades and both training objectives.", "",
             "| Model | Tone pair | Toning triple | Shadow transition | Black fade | Tone peak (nits) | "
             "Toning peak | Positive join | Negative join | Pivot | Placement steps |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, fields in data["designs"].items():
        d = model.Design.read(fields)
        t, m, x, y, z, transition, fade, peak, high, join, last = d.locations
        p = data["placement"][key]
        n = "fixed" if p.get("fixed") else str(p["iterations"]) + (" (fallback)" if p["fallback"] else "")
        tail = f"— | {last:.4f}" if d.f9 else f"{last:.4f} | —"
        lines.append(f"| {key} | {t:.3f}, {m:.3f} | {x:.3f}, {y:.3f}, {z:.3f} | {transition:.3f} | "
                     f"{fade:.3f} | {control_toning.nits(peak):.3f} | {high:.3f} | {join:.4f} | {tail} | {n} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "costs", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--result", action="append", type=Path, required=True)
    args = parser.parse_args()
    data = collect([run.read(p) for p in args.result], run.read(args.costs), run.read(args.selection))
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, {"next": [data["designs"][k] for k in data["next"]],
                               "placement": {k: data["placement"][k] for k in data["next"]}}, "selection.json")
    (args.output_dir / "summary.md").write_text(warp_report.markdown(data) + landmarks(data))


if __name__ == "__main__":
    main()
