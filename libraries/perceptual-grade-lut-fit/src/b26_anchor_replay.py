"""Replay fixed highlight layouts and measure each input at fixed physical EV."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, b02_tone, b22_fit, b25_audit, b25_replay
from . import b26_anchor_model as anchors, b26_anchors as study, b26_display, b26_host, b26_place
from . import b26_round_replay, b26_white as white, chart_fit, control_landmarks, linear, optimizer


def travel(d, z, theta):
    nominal, room = b25_audit._travel(d, z, theta)
    if isinstance(d, anchors.Design):
        # A conditional solver unit can have ample space even when both
        # physical sources are pinned against the same ceiling.
        lo, hi = d.peak_ev_limits
        ev = np.log2(theta[anchors.PEAK] / d.peak_nits)
        nominal[anchors.PEAK] = np.array([ev - lo, hi - ev]) / (hi - lo)
        room[anchors.PEAK] = anchors.peak_travel(d, theta)
    return nominal, room


@partial(jax.jit, static_argnums=(0,))
def _curve(d, theta):
    target = alt_order_knots.knots(d.locations)[0]
    slope = isinstance(d, white.Design)
    ids = jnp.array([11, anchors.PEAK] if isinstance(d, anchors.Design) else [11])
    samples = jnp.linspace(100., control_landmarks.neutral(10000.), 2049)

    def apply(ev):
        edited = theta.at[ids].set(theta[ids] * jnp.exp2(ev[:len(ids)]))
        if slope:
            # The contrast value is already in stops. Differentiate with
            # respect to a physical stop while holding source nits fixed.
            curve = white.prepare(edited.at[white.CONTRAST].add(ev[1]), target, d)
        else:
            curve = anchors.prepare(edited, target, d)
        return b02_tone.remap(samples, curve, 12), curve

    return jax.jacfwd(apply, has_aux=True)(jnp.zeros(len(ids) + int(slope)))


def geometry(curve):
    """Differentiate the rational quadratic on both sides of each upper join."""
    x, y, secants, slopes = map(np.asarray, curve)
    if (not all(np.isfinite(v).all() for v in curve) or min(np.diff(x)) <= 0.
            or min(np.diff(y)) <= 0. or min(slopes) <= 0. or min(secants) <= 0.):
        raise ValueError("Invalid Tone spline")
    t = np.linspace(0., 1., 1025)
    width = np.diff(x)[3:, None]
    r = secants[3:, None]
    left, right = slopes[3:-1, None], slopes[4:, None]
    k = left + right - 2. * r
    den = r + k * t * (1. - t)
    v = (r * t**2 + left * t * (1. - t)) / den
    first = (2. * r * t + (left - k * v) * (1. - 2. * t)) / den
    second = 2. * (r - left + k * (v - first * (1. - 2. * t))) / den
    slope = first * r
    curvature = 100. * np.abs(second * r / width) / (1. + slope**2)**1.5
    if not np.isfinite(curvature).all() or slope.min() <= 0.:
        raise ValueError("Nonmonotone or nonfinite highlight interval")
    i, j = np.unravel_index(curvature.argmax(), curvature.shape)
    return dict(source=x.tolist(), target=y.tolist(), slopes=slopes.tolist(),
                peak_curvature=float(curvature[i, j]), peak_source_j=float(x[3+i] + width[i, 0] * t[j]),
                minimum_slope=float(slope.min()), maximum_slope=float(slope.max()),
                terminal_slope=float(slopes[-1]))


def response(d, theta):
    jac, curve = _curve(d, theta)
    jac = np.asarray(jac)
    rms = np.sqrt(np.mean(jac**2, axis=0))
    if not np.all(np.isfinite(rms)):
        raise ValueError("Nonfinite highlight control response")
    independence = None
    if len(rms) == 2:
        scale = np.prod(rms)
        cosine = np.mean(jac[:, 0] * jac[:, 1]) / scale if scale else 1.
        independence = float(np.clip(1. - cosine**2, 0., 1.))
    return dict(geometry(curve), rms_per_ev=rms.tolist(), independence=independence)


def highlights(y, residual, weights):
    """Same pre-Grade source support for every layout regardless of its exposure."""
    result = {}
    for level in (203, 1000):
        mask = (y * study.WHITE > level) & (weights > 0.)
        mass = weights[mask].sum()
        result[str(level)] = dict(count=int(mask.sum()), mass=float(mass / weights.sum()),
                                  mse=optimizer.replay_loss(residual[mask], weights[mask]) if mass else None)
    return result


def diagnostics(d, theta, mode, source, scene, target, mass, scores, host, engine):
    _, coords = engine.render(theta, scene, mode=mode, design=d)
    support = mass > 0.
    if source.size == 256:
        support &= source.holdout
    diff = np.asarray(coords)[support] - chart_fit.target_coordinates(target[support], mode)
    high = highlights(source.pixels[support, 1], diff, mass[support])
    checked = {}
    if mode == "aces":
        ap1 = engine.render_ap1(theta, scene, design=d)
        checked = b26_host.verify(host, ap1, target, source, mass, scores)
    return high, checked


def _fits(args, entry, budget, bank):
    fits = {}
    for path in args.fit:
        item = run.read(path)
        if (item.get("unused") or item["view"] != anchors.VIEW or item["index"] != entry["index"]
                or item["design"] != entry["design"] or tuple(item["budget"]) != budget
                or len(item["inputs"]) != len(item["fits"])):
            raise ValueError("Changed fit layout, view or budget")
        for info in item["inputs"]:
            name = info["grade"]
            if name in fits or item["mode"] != info["mode"] or info not in bank["inputs"]:
                raise ValueError("Changed or duplicate fit inputs")
            fits[name] = item["fits"][name]
    if fits.keys() != {r["grade"] for r in bank["inputs"]}:
        raise ValueError("Missing fitted grade")
    return fits


def replay(args):
    bank = run.read(args.layouts)
    if args.long and args.index >= 24:
        entry = white.entry(bank, args.index)
        d, engine = white.design(entry), white
    elif args.index >= len(bank["next"]):
        if not args.fit or not all(run.read(p).get("unused") for p in args.fit):
            raise ValueError("Unexpected extra fit")
        return dict(unused=True)
    else:
        entry = bank["next"][args.index]
        d, engine = study.design(entry), anchors
    budget = study.BUDGET if args.long else study.SCREEN
    reference = run.read(args.reference)
    b26_round_replay._check_inputs(args, bank["inputs"])
    if (reference["selected"] != study.SOURCE or reference["inputs"] != bank["inputs"]
            or bank["view"] != engine.VIEW):
        raise ValueError("Mismatched B26 training reference")
    frozen = reference["models"][study.SOURCE]
    reuse = args.long and entry["index"] == 1
    if reuse:
        if (args.fit or frozen["design"] != d.fields() or frozen["view"] != engine.VIEW
                or tuple(frozen["budget"]) != budget or frozen["inputs"] != bank["inputs"]):
            raise ValueError("Cannot reuse the B26-003 fit")
    else:
        fits = _fits(args, entry, budget, bank)
    rows = []
    scene = None
    for (path, mode), info, base in zip(args.input, bank["inputs"], frozen["grades"], strict=True):
        grade = Path(path)
        source, target, mass, meta = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 256)
        if info != meta or base["grade"] != grade.stem or base["mode"] != mode:
            raise ValueError("Changed 256 input")
        if scene is None:
            scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
        if reuse:
            row = dict(base)
        else:
            row = b25_replay.replay(d, fits[grade.stem], mode, args.chart, grade, args.profile, info,
                                    budget=budget, starts=study.starts(d, mode, budget), engine=engine)
        if not 0. < row["normalizer"] == base["normalizer"] < np.inf:
            raise ValueError("Unmatched pilot normalization")
        theta = b25_replay.settings(d, mode, row["unit"], engine=engine)
        if reuse:
            scored = b25_replay.errors(d, theta, mode, source, target, mass, engine=engine)
            if any(not np.isclose(row[k], v, rtol=1.e-9, atol=1.e-11) for k, v in scored.items()):
                raise ValueError("B26-003 no longer replays at the same scores")
        row["highlights"], row["host"] = diagnostics(d, theta, mode, source, scene, target, mass, row, args.host, engine)
        row["curve"] = response(d, theta)
        rows.append(row)

    def responses(design, grades):
        yield response(design, jnp.asarray(design.reset))
        for row, check in zip(rows, grades, strict=True):
            if row["grade"] != check["grade"]:
                raise ValueError("Audit and curve order differ")
            yield row["curve"]

    audit = b25_audit.audit(d, rows, scene, engine=engine, domain_factory=b26_place.Domain,
                            prepare=engine.prepare, travel=travel, responses=responses)
    return dict(index=entry["index"], model="rounded", design=d.fields(), view=engine.VIEW, label=entry["label"],
                code=d.key, budget=budget, inputs=bank["inputs"], grades=rows, audit=audit)


def validate(args):
    replayed = run.read(args.replay)
    if replayed.get("unused"):
        return replayed
    b26_round_replay._check_inputs(args, replayed["inputs"])
    if tuple(replayed["budget"]) != study.BUDGET or replayed["view"] != anchors.VIEW:
        raise ValueError("Expected a confirmed B26 result")
    fields = replayed["design"]
    if fields.get("white_contrast"):
        d, engine = white.design(dict(design=fields, dual=False, white=True, legal=True)), white
    else:
        d, engine = study.design(dict(design=fields, dual="peak_nits" in fields, legal=True)), anchors
    grades = {}
    for (path, mode), info, row in zip(args.input, replayed["inputs"], replayed["grades"], strict=True):
        grade = Path(path)
        source, target, mass, meta = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 512)
        if (row["grade"] != grade.stem or row["mode"] != mode or meta["chart_sha256"] == info["chart_sha256"]
                or any(info[k] != meta[k] for k in (*b26_display.PROFILE, "grade", "mode", "objective"))):
            raise ValueError("Changed 512 replay profile or grade")
        theta = b25_replay.settings(d, mode, row["unit"], engine=engine)
        scores = b25_replay.errors(d, theta, mode, source, target, mass, engine=engine)
        scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
        high, host = diagnostics(d, theta, mode, source, scene, target, mass, scores, args.host, engine)
        inverse, _ = b25_audit._roundtrip(d, theta, scene, engine=engine)
        grades[grade.stem] = dict(scores, inputs=meta, validation_host=host, validation_highlights=high,
                                  roundtrip=inverse)
    return dict(index=replayed["index"], design=d.fields(), view=engine.VIEW, grades=grades)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "host", "output-dir", "reference", "layouts", "replay"):
        p.add_argument("--" + name, type=Path, required=name in ("chart", "profile", "host", "output-dir"))
    p.add_argument("--fit", type=Path, action="append", default=[])
    p.add_argument("--long", action="store_true")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--input", action="append", nargs=2, required=True)
    args = p.parse_args()
    run.pin(args.index, 24)
    run.save(args.output_dir, validate(args) if args.replay else replay(args))


if __name__ == "__main__":
    main()
