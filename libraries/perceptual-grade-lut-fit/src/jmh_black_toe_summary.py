"""Matched lift ranges and fitted results for the two-control shadow study."""
from dataclasses import replace

import numpy as np

from . import jmh_black_toe_model as model, jmh_control_study as control
from . import jmh_controls as mc, jmh_duo_probe as probe, jmh_shadow as sh


def lift(d, v):
    """Full travel to the legal input minimum, without stopping at the 0.2 target."""
    x, _, ev, _, _ = probe._ramp(d, v)
    level = v.get(model.LEVEL, 0.)
    band = np.interp(probe.EXPOSURES, ev, x)
    minimum = mc._context(v)[2][0]

    def heights(edits):
        j = control.tone(band, model.curve(d, edits))
        return model.black(d, j, level) - level

    start = heights(v)
    end = heights(v | {sh.LOW: minimum})
    if not np.isfinite([start, end]).all() or np.any(start <= 0.) or np.any(end < start - 1.e-10):
        raise ValueError("Invalid lift travel")
    return float(np.log2(end / start).mean())


def ranges():
    # Hold all physical controls fixed to isolate falloff and tangent.
    # The 36 J Brightness row is diagnostic only. It was never fitted.
    for end in (30, 36, 45):
        for law in ("fixed", "secant", "arc", "soft", "lift"):
            d = (replace(model.design("fixed-30"), endpoint=end) if law == "fixed"
                 else model.design(f"toe-{law}-{end}"))
            name = "Brightness" if law == "fixed" else "Toe " + law.title()
            yield name, end, lift(d, {}), lift(d, sh.mixed(d))


def write(data, output):
    rows = data["models"] | {"fixed-30": data["brightness"]}
    lines = [
        "# Black Level and Toe",
        "",
        "The Toe reference uses the Round 002 edits on the original fitted looks.",
        "The Brightness comparator uses its own Study 004 fits and edit path.",
        "Mean and worst holdout changes compare nine individually normalized grade losses.",
        "Validation balances Open XYZ and Display equally. Lower losses are better.",
        "",
        "| Curve | Holdout mean Δ | Worst Δ | Grade hits + blocked | Validation | Signed part | Peak holdout overlap | Least holdout independent energy | Missed broad edits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in rows.items():
        fit, p = r["fit"], r["probe"]
        totals = data["brightness_replay"] if key == "fixed-30" else data["replay"]["totals"]
        score = totals["validation"]["balanced"]
        h = p["checks"]["holdout"]
        lines.append(f'| {key} | {fit["mean"]:+.2f}% | {fit["worst"]:+.2f}% | {fit["pressure"]} | '
                     f'{score["double"][key]:.6f} | {score["signed"][key]:.6f} | {h["max_overlap"]:.2%} | '
                     f'{h["min_unique"]:.2%} | {p["summary"]["blocked"]} |')
    lines += ["", "## Confirmation checks", ""]
    for key in data["models"]:
        if key != "current":
            failures = data["models"][key]["failures"]
            lines.append(f'- **{key}** ' + (", ".join(failures) if failures else "passed"))
    lines += [
        "", "## Shadow response to an initial slope change", "",
        "Each entry averages the signed change in stops of J above the floor over the",
        "starting −9 to −3 EV band, then over the looks with enough slope travel.",
        "The last column counts unavailable slope edits out of 44. Positive slope changes lift.",
        "",
        "| Curve | +¼ | +½ | −¼ | −½ | Unavailable |", "|---|---:|---:|---:|---:|---:|",
    ]
    for key, r in rows.items():
        steps = r["probe"]["summary"]["toe_steps"]
        bands = [steps[f"{step:+.2f}"]["mean_band"] for step in probe.TOE_STEPS]
        missing = sum(step["blocked"] for step in steps.values())
        cells = " | ".join("—" if v is None else f"{v:+.3f}" for v in bands)
        lines.append(f"| {key} | {cells} | {missing} |")
    lines += [
        "", "## Maximum lift from identical controls", "",
        "Move the low input all the way to its minimum. The columns show stops of J above",
        "the floor averaged in log space. The larger target is +0.200. This isolates the",
        "control travel without a refit. The fixed 36 J Brightness row is an extra diagnostic.",
        "The mixed look starts from the same settings. Its resulting curves can differ.",
        "",
        "| Curve | Black falloff at zero lift | Reset | Mixed |", "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {name} | {end} J | {reset:.3f} | {mixed:.3f} |" for name, end, reset, mixed in ranges())
    (output / "summary.md").write_text("\n".join(lines) + "\n")
