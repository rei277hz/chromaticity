"""Measure one-tick edits after fitting, including the Low Midtones search floor."""
import os
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_black, alt_order_knots, alt_order_run as run, b22_fit, b25_grid as grid
from . import b25_layout as layout, b25_model as model, b25_place, chart_fit, control_landmarks, optimizer


def probes(d, selection, *, domain=None, minimum_endpoint=0.):
    historical = domain is None
    if historical:
        domain = layout.Domain(d)
    else:
        # Recreate the exact geometric neighbors, scoring them by the largest
        # Black slider fraction needed to preserve every Grade's fitted lift.
        travel = SimpleNamespace(score=lambda v: minimum_endpoint / v[6])
        ticks = grid.neighbors(d, selection, travel, domain=domain)
    for i in layout.ACTIVE:
        name = layout.NAMES[i]
        for direction in ("lower", "upper"):
            probe = selection["neighbors"][name][direction]
            value = probe["value"]
            if not historical:
                tick = ticks[name][direction]
                if any(tick[key] != probe[key] for key in ("legal", "value")):
                    raise ValueError("Changed photographic neighbor")
                if not tick["legal"] or tick["ratio"] > 1.:
                    continue
            elif value is None and i == 0 and direction == "lower":
                # The historical -6 EV search floor is inside the physical
                # input box. Measure one lower tick without changing the grid.
                value = selection["grid"][name] - grid.step(i, selection["level"])
            if value is None:
                continue
            v = domain.base.copy()
            v[i] = control_landmarks.neutral(grid.WHITE * 2.**value) if i in layout.EV else value
            yield name, direction, value, v, bool(domain.valid(v)), probe["legal"]


def loss(d, theta, mode, data, v, *, engine=model):
    # Fixed source nits and fixed Black lift, including when the endpoint moves.
    moved = theta.copy()
    moved[alt_black.LEVEL] *= d.locations[6] / v[6]
    scene, expected, weights = data
    _, coords = engine.render(moved, scene, mode=mode, design=d,
                              knots=alt_order_knots.knots(v[:11]), shapes=v[11:])
    return optimizer.replay_loss(np.asarray(coords) - expected, weights)


def training(args, decision, row, d):
    for (path, mode, _), fit, info in zip(args.input, row["grades"], decision["inputs"], strict=True):
        source, target, mass, meta = b22_fit.inputs(args.chart, Path(path), args.profile, mode, "photo", 256)
        if meta != info or fit["grade"] != meta["grade"]:
            raise ValueError("Mismatched sensitivity inputs")
        data = chart_fit.training_inputs(source, target, mass, mode)
        theta = np.asarray(model.decode(np.asarray(fit["unit"]), d.mask(mode), d))
        yield fit, mode, data, theta


def measure(d, selection, rows, *, engine=model, domain=None):
    """Replay complete training rows at fixed physical controls with no refit."""
    results = {layout.NAMES[i]: {} for i in layout.ACTIVE}
    base = (layout.Domain(d) if domain is None else domain).base
    minimum_endpoint = 0.
    if domain is not None:
        rows = list(rows)
        minimum_endpoint = d.locations[6] * max(fit["unit"][alt_black.LEVEL] for fit, *_ in rows)
    entries = list(probes(d, selection, domain=domain, minimum_endpoint=minimum_endpoint))
    for fit, mode, data, theta in rows:
        baseline = loss(d, theta, mode, data, base, engine=engine)
        if not 0. < baseline < np.inf or not np.isclose(baseline, fit["fit"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Changed fixed control replay")
        for name, side, value, v, inside, legal in entries:
            probe = results[name].setdefault(side, dict(value=value, in_domain=inside, legal=legal, changes={}))
            measured = loss(d, theta, mode, data, v, engine=engine)
            probe["changes"][fit["grade"]] = 100. * (measured / baseline - 1.)
    for pair in results.values():
        for probe in pair.values():
            probe["mean"] = fmean(probe["changes"].values())
    return results


def summary(code, results, *, note="An asterisk indicates a probe outside the search or shape limits."):
    lines = [f"# {code} · Fixed-control sensitivity", "",
             "Changes in mean photographic training error for a one-tick edit. Source nits and Black lift stay "
             f"fixed. {note} These probes do not participate in fitting or selection.", "",
             "| Landmark | Lower tick | Change | Upper tick | Change |", "|---|---:|---:|---:|---:|"]
    for name, pair in results.items():
        fields = [name]
        for side in ("lower", "upper"):
            if side not in pair:
                fields.extend(["—", "—"])
                continue
            probe = pair[side]
            mark = "" if probe["legal"] else "*"
            fields.extend([f'{probe["value"]:.5g}{mark}', f'{probe["mean"]:+.2f}%'])
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = b25_place.parser()
    parser.add_argument("--decision", type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 1)
    decision = run.read(args.decision)
    code = decision["selected"] or decision["ranking"][0]
    row = decision["models"][code]
    d = model.Design.read(row["design"])
    results = measure(d, row["selection"], training(args, decision, row, d))
    run.save(args.output_dir, dict(code=code, selected=decision["selected"], probes=results))
    (args.output_dir / "summary.md").write_text(summary(code, results))


if __name__ == "__main__":
    main()
