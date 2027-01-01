"""Short paired and fresh full-budget shadow fits, using training and 256 holdout only."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    # Bound the XLA pools before importing modules that create device arrays.
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, required=True)
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane % len(lanes)])

import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, alt_toning, b02_tone, b22_fit, jmh_decide, jmh_shadow as sh
from . import jmh_train, linear, ok_model, ok_score, ok_train, pg01_matrix, pg01_solver, pg01_spec as spec


FORMAT = "pg01-jmh-shadows-v1"
SHORT, FULL = 60, 500


@dataclass(frozen=True)
class Objective:
    mse: tuple
    decode = staticmethod(sh.decode)

    def predict(self, theta, scene, *, mode, design):
        rgb = sh.grade(theta, scene, design=design, display=mode == "aces")
        xyz = ok_train.viewed(rgb, mode)
        return xyz, ok_train.normalized(ok_train.features(xyz), self.mse)


def encode(d, values, mode):
    """Recover the declared settings in optimizer coordinates, including the AP1 matrix."""
    theta = sh.parameters(d, values)
    unit = d.origin.copy()
    unit[:9] = pg01_matrix.to_unit(theta[:9])
    for name in d.names_for(mode):
        i = sh.INDEX[name]
        if i < 9:
            continue
        lo, hi = d.limits[name]
        if name == "warp_neutral_protection":
            unit[i] = np.sqrt(np.log(values[name] / lo) / np.log(hi / lo))
        else:
            unit[i] = (values[name] - lo) / (hi - lo)
    if d.has_input:
        unit[9:12] = d.base.input_units(np.log2(theta[9:12] / d.base.reset[9:12]))
    if np.any((unit < -1.e-9) | (unit > 1. + 1.e-9)):
        raise ValueError("Invalid transferred input")
    unit = np.clip(unit, 0., 1.)
    decoded = np.asarray(pg01_solver.physical(unit, d.mask(mode), d, evaluator=sh))
    bad = [k for k in values if not np.isclose(decoded[sh.INDEX[k]], theta[sh.INDEX[k]], atol=1.e-9, rtol=1.e-9)]
    if bad:
        raise ValueError(f"Transfer does not recover the requested controls {bad}")
    return unit


def transfer(d, original, mode):
    """Maintain the original inputs. For a changed toe, match its height or tangent."""
    base = sh.design("current")
    theta = sh.parameters(base, original)
    src, dest, rates, slopes = sh.curve(base, theta)
    result = {k: original.get(k, 0.) for k in d.names_for(mode)}
    if d.has_input:
        result[sh.LOW] = float(np.log2(theta[9] / d.reset[9]))
    else:
        chord = dest[2] / src[2]
        if d.tone == "depth":
            f = d.fraction
            y = b02_tone.remap(f * src[2], (src, dest, rates, slopes), 12) / dest[2]
            result[sh.DEPTH] = float(np.log2(f * (1. - y) / (y * (1. - f))))
        result["shadow_contrast"] = float(np.log2(slopes[int(d.tone != "toe")] / chord))
    if d.layout[4] != base.layout[4] or d.tint == "merged":
        knots = jnp.array([0., *base.layout[3:6], 100., base.layout[6]])
        pair = alt_toning._offset(("tint-smooth", "tint-linear-tail"), jnp.asarray(theta),
                                  jnp.asarray(d.layout[4]), knots=knots)
        result.update(zip(sh.LOW_TINT, map(float, pair), strict=True))
    if d.layout[3] != base.layout[3]:
        # Interpolate at the new S in the old curve, even if L also changes.
        result.update(zip(sh.SHADOWS, sh.compensate(original, base.layout, (*d.layout[:4], *base.layout[4:])),
                          strict=True))
    clips = {}
    for k, v in result.items():
        value = float(np.clip(v, *d.limits[k]))
        if abs(value - v) > 1.e-9:
            clips[k] = float(v)
        result[k] = value
    return result, clips


def check(d, mode, fit):
    unit = np.asarray(fit["fit"]["unit"])
    if (unit.shape != d.origin.shape or not np.all((unit >= 0.) & (unit <= 1.))
            or not d.certified(d.warp_values(unit))):
        raise ValueError("Invalid fitted control vector")
    mask = d.mask(mode)
    theta = np.asarray(pg01_solver.physical(unit, mask, d, evaluator=sh))
    chosen = fit["linear"]["selected"]
    matrix = pg01_matrix.matrix_from_values(theta[:9])
    if (not pg01_matrix.safe(matrix) or not np.allclose(matrix, chosen["matrix"], rtol=1.e-8, atol=1.e-10)
            or not np.array_equal(unit[9:], chosen["nonlinear"])):
        raise ValueError("Unrecoverable Linear stage")
    controls = sh.controls(d, theta, mode)
    export = sh.parameters(d, controls)
    if not np.allclose(export[mask], theta[mask], rtol=1.e-9, atol=1.e-10):
        raise ValueError("Physical sliders do not replay")
    return controls, export


def trial(args):
    selection = run.read(args.selection) if args.selection else None
    if selection:
        if selection["format"] != FORMAT:
            raise ValueError("Unrecognized selection")
        keys = selection["next"]
        if args.slot >= len(keys):
            return dict(unused=True, slot=args.slot)
        key = keys[args.slot]
    else:
        key = args.id
    return fit_design(args, sh.design(key), selection)


def fit_design(args, d, selection=None, *, transfer_fn=transfer):
    """Fit one low-curve design on the shared starts and verify the exported controls."""
    key = d.key
    workers = len(os.sched_getaffinity(0))
    mode = args.mode
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, mode)
    name = info["grade"]
    ref = sh.frozen()["inputs"][name]
    if (ref["training"] != info or not np.allclose(ref["mse"], mse, atol=0., rtol=1.e-10)
            or selection and info not in selection["inputs"]):
        raise ValueError("Unmatched input or training normalization")
    objective = Objective(mse)
    steps = args.steps
    warm = None
    if steps == SHORT:
        old, = [r for r in sh.frozen()["model"]["fits"] if r["grade"] == name]
        values, clips = transfer_fn(d, old["controls"], mode)
        unit = encode(d, values, mode)
        matrix = linear.ap1_matrix(sh.parameters(d, values), d.linear_axes)
        starts = [pg01_solver._replace(d.origin, np.zeros((3, 3))),
                  pg01_solver._replace(unit, np.asarray(matrix) - np.eye(3))]
        warm = dict(controls=values, clipped=clips)
        fit = pg01_solver.solve_offsets(d, mode, rows, workers, steps, starts, b22_fit.PILOT_STEPS,
                                         b22_fit.TRAVEL_WEIGHT, evaluator=objective)
    else:
        fit = pg01_solver.solve(d, mode, rows, workers, steps, jmh_train.starts(d, mode),
                                b22_fit.PILOT_STEPS, b22_fit.TRAVEL_WEIGHT, evaluator=objective)
    controls, theta = check(d, mode, fit)
    status = jmh_decide.physical_travel(d, controls, theta, sh.DEFAULTS)
    primary = b22_fit.inputs(args.chart, args.grade, args.profile, mode, "photo", 256)
    losses, inverse, _ = ok_score.chart_scores(d, theta, mode, mse, primary, validation=False)
    if not np.isclose(losses["train"]["mix"], fit["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Recovered controls changed the training loss")
    row = dict(grade=name, mode=mode, steps=steps, optimizer=fit, controls=controls, losses=losses,
               inverse=[inverse], inverse_error=inverse["error"], travel_status=status, transfer=warm,
               hits=[k for k, v in status.items() if v["status"] in ("endpoint", "blocked")])
    return dict(format=FORMAT, id=key, inputs=info, mse=list(mse), fit=row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "profile", "grade"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--selection", type=Path)
    p.add_argument("--slot", type=int, nargs="+")
    p.add_argument("--steps", type=int, choices=[SHORT, FULL], required=True)
    p.add_argument("--id", nargs="+")
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = p.parse_args()
    import jax
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    results = []
    for key in args.slot if args.selection else args.id:
        fields = dict(vars(args))
        fields["slot" if args.selection else "id"] = key
        results.append(trial(argparse.Namespace(**fields)))
    run.save(args.output_dir, results)


if __name__ == "__main__":
    main()
