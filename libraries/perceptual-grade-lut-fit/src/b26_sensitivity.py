"""Full-training one-tick sensitivity of the selected B26 Precision layout."""
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b25_layout as layout, b25_place, b25_replay, b25_sensitivity as prior
from . import b26_round as rounding, b26_round_fit, b26_view as view


def frozen(d, row, rows):
    for (mode, _, data, ref), fit, info in zip(rows, row["grades"], row["inputs"], strict=True):
        if (fit["mode"] != mode or info["mode"] != mode or fit["grade"] != info["grade"]
                or fit["normalizer"] != ref or not 0. < ref < np.inf):
            raise ValueError("Changed Grade or pilot normalization")
        theta = b25_replay.settings(d, mode, fit["unit"], engine=view)
        if view.controls(d, theta, mode) != fit["controls"]:
            raise ValueError("Changed frozen controls")
        yield fit, mode, data, np.asarray(theta)


def evaluate(decision, rows, inputs):
    if decision.get("view") != view.VIEW or decision["inputs"] != inputs:
        raise ValueError("Expected the same nine-grade OpenDRT training inputs")
    code = decision["selected"]
    result = dict(code=code, selected=code, view=view.VIEW, inputs=inputs, probes={})
    if code is None:
        return result
    base, entry = rounding.placement(decision["placement"], inputs)
    row = decision["models"][code]
    selection = row["selection"]
    d = layout.updated(base, selection["v"])
    domain = rounding.Domain(d, entry["expanded"])
    if (decision["ranking"][0] != code or row["failures"] or row["view"] != view.VIEW
            or row["model"] != "rounded" or tuple(row["budget"]) != b26_round_fit.BUDGET
            or row["inputs"] != inputs or not selection["legal"] or not domain.interior(domain.base)
            or d.fields() != selection["design"] or row["design"] != d.fields()):
        raise ValueError("Mismatched rounded B26 winner")
    probes = prior.measure(d, selection, frozen(d, row, rows), engine=view, domain=domain)
    return dict(result, design=d.fields(), expanded=entry["expanded"], probes=probes)


def main():
    parser = b25_place.parser()
    parser.add_argument("--decision", type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 1)
    result = evaluate(run.read(args.decision), *rounding.training(args))
    run.save(args.output_dir, result)
    if result["selected"] is None:
        text = "No rounded layout passed the 256 checks. No winner to probe.\n"
    else:
        text = prior.summary(result["code"], result["probes"], note=(
            "Each change uses all supported training pixels and averages the percentages across two Open XYZ "
            "and seven OpenDRT v1.1.0 display grades. A dash means no eligible move."))
    (args.output_dir / "summary.md").write_text(text)


if __name__ == "__main__":
    main()
