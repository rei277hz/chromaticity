"""B26 training-only transfer of the cell 18 winner into unchanged B25."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b13_fit, b22_fit, b25_audit, b25_effective, b25_fit
from . import b25_model, b25_replay, b26_bridge, chart_fit, control_convergence, linear


GRADE = "ev0-rgc-8547"
CELL = 18
SPLITS = ("fit", "holdout", "validation")
CONTROLS = ("exposure", "cr_spread", "yb_spread", "input_highlights_ev", "warp_neutral_protection",
            "merged_black_level", "saturation_contrast", "saturation_stops", "shadow_saturation",
            "highlight_saturation")


def start(d, source, training, normalizer):
    """Check donor identity and training selection without accessing its evaluation scores."""
    donor = b26_bridge.design(d, CELL)
    fit = source["fit"]
    if (source["grade"] != GRADE or source["cell"] != CELL or source["design"] != donor.fields()
            or source["inputs"] != training or fit["normalizer"] != normalizer
            or fit["penalty_weight"] != b22_fit.TRAVEL_WEIGHT):
        raise ValueError("Unexpected cell 18 source, training profile or travel scale")
    for (_, i, expected), row in zip(b25_fit.starts(donor, "xyz"), fit["starts"], strict=True):
        if (row["start"] != i or row["iterations"] > b25_fit.BUDGET[1]
                or not np.allclose(expected, row["initial_unit"], rtol=0., atol=1.e-12)
                or not np.isclose(row["objective"], row["loss"] + row["penalty_cost"], rtol=1.e-9)):
            raise ValueError("Mismatched donor trial")
    winner = min(fit["starts"], key=lambda r: r["objective"])
    if (fit["reset_loss"] <= winner["objective"] or winner["start"] != fit["start"]
            or winner["best_unit"] != fit["unit"] or winner["loss"] != fit["loss"]):
        raise ValueError("Changed cell 18 training winner")
    z = np.asarray(fit["unit"])
    # The two designs have the same unit decoder. Black's physical bound
    # changes downstream when the native endpoint is restored.
    theta = b25_replay.settings(d, "xyz", z)
    transfer = b25_replay.settings(donor, "xyz", z, engine=b26_bridge)
    if not np.array_equal(theta, transfer):
        raise ValueError("Incompatible donor controls")
    return z


def penalties(d, normalizer):
    scale = normalizer * b22_fit.TRAVEL_WEIGHT
    if not 0. < scale < np.inf:
        raise ValueError("Invalid B25 travel normalization")
    costs = {key: b13_fit.grade_reserve(d, "xyz", scale) for key in ("native", "travel_only")}
    if not costs["native"].reserve:
        raise ValueError("Expected native B25 response reserve")
    costs["travel_only"].reserve = False
    return costs


def continue_fit(d, z, training, cost):
    work, _ = control_convergence.worker(training, [(d, 0, z.copy())], "xyz", "scaled", b25_fit.BUDGET[1],
                                         trace=False, model=b25_model.Backend(d), kernels=cost)
    row = work(0)
    if not np.array_equal(row["initial_unit"], z):
        raise ValueError("Continuation started from different controls")
    return dict(unit=row["best_unit"], objective=row["jax_loss"], steps=row["iterations"], stop=row["termination"])


def measure(d, row, costs, charts):
    unit = np.asarray(row["unit"])
    theta = b25_replay.settings(d, "xyz", unit)
    scores = {k: v for data in charts for k, v in b25_replay.errors(d, theta, "xyz", *data[:3]).items()}
    penalty = {k: c.penalty(unit)[0] for k, c in costs.items()}
    objectives = {k: scores["fit"] + v for k, v in penalty.items()}
    controls = b25_audit._controls(d, "xyz", unit, np.asarray(theta), b25_model.controls(d, theta, "xyz"))
    scene = charts[1][0].pixels @ linear.XYZ_D65_TO_AP1.T
    roundtrip, _ = b25_audit._roundtrip(d, theta, scene)
    return dict(**row, scores=scores, objectives=objectives, penalty=penalty, controls=controls, roundtrip=roundtrip,
                limits=[k for k, c in controls.items() if c["status"] in ("near", "blocked", "endpoint")])


def analyze(args):
    run.pin(0, 2)
    study, source = run.read(args.study), run.read(args.source)
    fits = b25_effective.frozen(study, GRADE)
    d, _, cold = fits["b25"]
    a = b22_fit.inputs(args.chart, args.grade, args.profile, "xyz", "photo", 256)
    if a[3] != study["inputs"][b25_effective.GRADES.index(GRADE)]:
        raise ValueError("Changed B25 training inputs")
    z = start(d, source, a[3], cold["normalizer"])
    costs = penalties(d, cold["normalizer"])
    training = chart_fit.training_inputs(*a[:3], "xyz")
    trials = dict(cold=dict(unit=cold["unit"]), direct=dict(unit=z.tolist()))
    for key, cost in costs.items():
        trials[key] = continue_fit(d, z, training, cost)

    b = b22_fit.inputs(args.validation_chart, args.validation_grade, args.profile, "xyz", "photo", 512)
    if (b[3] != cold["inputs"] or b[3] != source["validation_inputs"]
            or b[3]["chart_sha256"] == a[3]["chart_sha256"]):
        raise ValueError("Mismatched 8547 independent chart")
    rows = {k: measure(d, trial, costs, (a, b)) for k, trial in trials.items()}
    for key in costs:
        if not np.isclose(rows[key]["objective"], rows[key]["objectives"][key], rtol=1.e-6):
            raise ValueError("Failed B25 continuation replay")
    if any(not np.isclose(cold[k], v, rtol=1.e-7) for k, v in rows["cold"]["scores"].items()):
        raise ValueError("Changed native B25 replay")
    return dict(grade=GRADE, inputs=a[3], validation_inputs=b[3], design=d.fields(), cell=CELL,
                donor_start=source["fit"]["start"], endpoint_before=source["design"]["locations"][6],
                endpoint_after=d.locations[6], donor=source["scores"], rows=rows,
                a02={k: fits["a02"][2][k] for k in rows["cold"]["scores"]})


def summary(result):
    yield "# B26 warm transfer on 8547"
    yield ""
    yield (f"Cell 18 used Black endpoint {result['endpoint_before']:.6f}. Direct copies its training winner "
           f"(start {result['donor_start']}) into B25 at endpoint {result['endpoint_after']:.6f}, preserving "
           "unit controls. Both continuations start there, with at most 200 additional training steps. Native "
           "uses the full B25 penalty. The other continuation retains only the base travel cost. Errors are "
           "photo-weighted UCS MSE without penalties. Percentages use A02_1000 on each split.")
    yield ""
    yield ("This diagnostic follows inspection of the bridge results. No evaluation pixels enter the optimizer "
           "and no transfer result is eligible for model selection.")
    yield ""
    yield "| Fit | Steps | Train | Holdout | 512 | Travel cost | Extra reserve | Inverse failures |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for label, scores in (("A02_1000", result["a02"]), ("Cell 18", result["donor"])):
        yield f"| {label} | — | " + " | ".join(f"{scores[s]:.5f}" for s in SPLITS) + " | — | — | — |"
    for key, row in result["rows"].items():
        penalty = row["penalty"]
        scores = row["scores"]
        errors = " | ".join(f"{scores[s]:.5f} ({100 * (scores[s] / result['a02'][s] - 1):+.2f}%)" for s in SPLITS)
        yield (f"| {key} | {row.get('steps', '—')} | {errors} | {penalty['travel_only']:.5f} | "
               f"{penalty['native'] - penalty['travel_only']:.5f} | {row['roundtrip']['failures']} |")
    yield ""
    yield "Both costs are evaluated on every B25 row. Stars mark controls with 5% or less remaining travel."
    yield ""
    yield "| Physical control | Cold B25 | Direct | Native | Travel only |"
    yield "|---|---:|---:|---:|---:|"
    for name in CONTROLS:
        values = [f"{r['controls'][name]['value']:.5f}" + (" ★" if name in r["limits"] else "")
                  for r in result["rows"].values()]
        yield f"| {name} | " + " | ".join(values) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile", "study", "source", "validation-chart", "validation-grade", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args)
    run.save(args.output_dir, result)
    (args.output_dir / "summary.md").write_text("\n".join(summary(result)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
