"""Measure three independent shadow edits against the signed open Grade."""
import argparse
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--slot", type=int)
    lane = early.parse_known_args()[0].slot
    lanes = cpu.partitions(16, 16, cpus_per_worker=1)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6] if lane is None else lanes[lane % len(lanes)])

import numpy as np
from . import alt_order_run as run, jmh_control_study as study, jmh_controls as mc, jmh_frozen
from . import jmh_joint as joint, jmh_probes as probes, jmh_shadow as sh, jmh_trio as tri
from . import jmh_trio_model as model

SPLITS = ("train", "holdout", "validation")
PAIRS = np.triu_indices(3, 1)
MID = "input_midtones_ev"
FORMAT = "jmh-shadows-003"


def physical(key):
    return (tri.LEVEL, sh.LOW if key == "current" else sh.DEPTH, tri.CONTRAST, MID, tri.MID)


def _gram(delta, w):
    a = (delta * np.sqrt(w)[None, :, None]).reshape(len(delta), -1)
    return a @ a.T


def collect(args, key, starts, splits):
    """Each entry is a 5x5 Gram matrix in the original physical settings."""
    d = model.design(key)
    first = next(name for name in starts if name not in ("reset", "mixed"))
    data = {}
    for name, v in starts.items():
        settings, step = probes._perturb(d, v, physical(key))
        data[name] = {}
        for split in splits:
            scene, weight, _ = study.samples(args, name if name not in ("reset", "mixed") else first, split)
            pixels = np.asarray(probes._render_changes(d, settings, scene)[-1])
            delta = (pixels[1::2] - pixels[::2]) / step[:, None, None]
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite signed shadow derivative")
            signed = (scene < 0.).any(axis=1)
            data[name][split] = {"all": _gram(delta, weight)}
            for label, mask in (("signed", signed), ("nonnegative", ~signed)):
                if mask.any():
                    data[name][split][label] = _gram(delta[:, mask], weight[mask])
    return data


def jacobian(info, v):
    """Derivative of physical controls w.r.t. displayed controls, holding all others fixed."""
    if info["design"] != "current":
        return np.diag([1., -1., 1., 1., 1.])
    M = joint.encode(tri.BASE, v)[2]
    original = np.array([v.get(k, 0.) for k in physical("current")])
    coords = tri.encode(info, v)
    J = np.eye(5)
    for i in range(1, 5):
        ends = []
        for step in (-1.e-5, 1.e-5):
            p = [*coords, original[3], M]
            p[i] += step
            try:
                settings = v | {MID: p[3]}
                mid, _, _, u, _ = joint._start(settings)
                settings[tri.MID] = joint._mid(joint._mapping(tri.BASE), mid, mid * u, p[4])
                changed = tri.decode(info, settings, p[:3], check_path=False)
                ends.append((step, np.array([changed.get(k, 0.) for k in physical("current")])))
            except ValueError:
                ends.append((0., original))
        (a, left), (b, right) = ends
        if b == a:
            raise ValueError("No independent local movement")
        J[i] = (right - left) / (b - a)
    return J


def response(G):
    """Pair cosines and the energy left after projection onto the four other sliders."""
    norm = np.sqrt(np.maximum(0., np.diag(G)))
    denom = np.where(norm > 1.e-12, norm, 1.)
    corr = G / denom[:, None] / denom
    unique = []
    for i in range(3):
        rest = np.arange(len(G)) != i
        link = corr[i, rest]
        projection = link @ np.linalg.pinv(corr[rest][:, rest], rcond=1.e-12, hermitian=True) @ link
        unique.append(float(np.clip(1. - projection, 0., 1.)) if norm[i] > 1.e-12 else 0.)
    return dict(overlap=np.abs(corr[PAIRS]).tolist(), unique=unique, rms=(norm[:3] / math.sqrt(3.)).tolist())


def compensation(info, v):
    l, _, _ = tri.encode(info, v)
    _, _, t = tri._raw(info, tri.encode(info, v))
    x = l / 45.
    a, b = info.get("s", (0., 0.))
    g, h = (info.get(k, (0., 0.)) for k in ("g", "h"))
    C = np.eye(5)
    C[2, 1] = -(a + b * t)
    C[0, 2] = -(h[0] + h[1] * x) / 45.
    C[0, 1] = -(g[0] + g[1] * x) / 45. + C[0, 2] * C[2, 1]
    return C


def ideal(G):
    """Per-look orthogonalization and separate upper bounds for triangular maps.

    A shear can subtract any combination of B,C from L, and B from C.
    Minimize each denominator by removing those directions. For each
    numerator project only onto the unavoidable directions. A free
    change of L can remove its remaining projection onto C after B and
    both Midtones are removed. Likewise L and C can both avoid B after
    removing Midtones. These ceilings need not hold simultaneously.
    """
    s = G[2, 1] / G[1, 1]
    Z = np.eye(5)
    Z[2, 1] = -s
    Z[0, 1:3] = -np.linalg.lstsq(G[1:3, 1:3], G[1:3, 0], rcond=1.e-12)[0]
    orthogonal = Z @ G @ Z.T
    best = response(orthogonal)
    ceiling = best["unique"].copy()
    ceiling[1] = response(G[np.ix_([1, 3, 4], [1, 3, 4])])["unique"][0]
    ceiling[2] = response(orthogonal[1:, 1:])["unique"][1]
    return dict(best, ceiling=ceiling)


def laws(base, starts, grams):
    """Learn integrable shears. Fit only on the nine training looks, never by scene."""
    names = [k for k in starts if k not in ("reset", "mixed")]
    coords = np.array([tri.encode(base, starts[k]) for k in names])
    G = np.array([grams[k]["train"]["all"] for k in names])
    slopes = G[:, 2, 1] / G[:, 1, 1]

    def fit(x, y, degree):
        X = np.stack((np.ones_like(x), x), axis=1)[:, :degree]
        result = np.linalg.lstsq(X, y, rcond=1.e-10)[0]
        return np.pad(result, (0, 2 - degree))

    for degree in (1, 2):
        s = fit(coords[:, 2], slopes, degree) if base["kind"] == "shear" else np.zeros(2)
        alpha = s[0] + s[1] * coords[:, 2]
        # Orthogonal projection of the floor response onto the other two edits.
        undo = np.array([np.linalg.lstsq(M[1:3, 1:3], M[1:3, 0], rcond=1.e-12)[0] for M in G])
        g = fit(coords[:, 0] / 45., 45. * (undo[:, 0] + alpha * undo[:, 1]), degree)
        h = fit(coords[:, 0] / 45., 45. * undo[:, 1], degree)
        for fraction in (0., .25, .5, .75, 1.):
            if not fraction and degree == 2 and not s.any():
                continue
            yield dict(base, s=s.tolist(), g=(fraction * g).tolist(), h=(fraction * h).tolist(),
                       degree=degree, compensation=fraction)


def aggregate(rows):
    pairs = np.array([r["overlap"] for r in rows])
    unique = np.array([r["unique"] for r in rows])
    return dict(mean_overlap=float(pairs.mean(axis=0).max()), max_overlap=float(pairs.max()),
                mean_unique=float(unique.mean(axis=0).min()), min_unique=float(unique.min()),
                pair_means=pairs.mean(axis=0).tolist(), independent_means=unique.mean(axis=0).tolist())


def gates(r):
    return [tag for tag, bad in (("mean overlap", r["mean_overlap"] > .80), ("peak overlap", r["max_overlap"] > .90),
                                 ("mean independence", r["mean_unique"] < .15), ("minimum independence", r["min_unique"] < .05))
            if bad]


def mapped(base, starts, physical_grams):
    result = {}
    for name, v in starts.items():
        J = jacobian(base, v)
        result[name] = {s: {k: J @ G @ J.T for k, G in parts.items()} for s, parts in physical_grams[name].items()}
    return result


def local(info, starts, grams):
    rows = {}
    for name, v in starts.items():
        C = compensation(info, v)
        stats = {s: {k: response(C @ G @ C.T) for k, G in parts.items()} for s, parts in grams[name].items()}
        rows[name] = dict(controls=v, **stats["train"]["all"], measurements=stats)
    checks = {s: aggregate([r["measurements"][s]["all"] for r in rows.values()])
              for s in next(iter(rows.values()))["measurements"]}
    failures = [s + " " + tag for s, summary in checks.items() for tag in gates(summary)]
    return dict(info=info, design=info["design"], looks=rows, checks=checks,
                summary=checks["train"].copy(), failures=failures)


def exact(args):
    _, fits = jmh_frozen.load(sh.frozen())
    starts = {"reset": {}, "mixed": sh.mixed(sh.design("current")), **fits}
    grams = collect(args, "current", starts, SPLITS)
    models = {}
    for kind in ("shear", "pivot"):
        base = dict(kind=kind, design="current")
        transformed = mapped(base, starts, grams)
        if kind == "shear":
            limits = {name: ideal(parts["train"]["all"]) for name, parts in transformed.items()}
            models["baseline"] = local(tri.BASELINE, starts, transformed)
            models["baseline"].update(label="Round 002 · a = ¼", failures=["reference"])
        for i, info in enumerate(laws(base, starts, transformed)):
            item = local(info, starts, transformed)
            item["label"] = f'{kind.title()} · degree {info["degree"]} · {info["compensation"]:.0%}'
            models[f"{kind}-{i}"] = item
    for item in models.values():
        finite(item)
    return dict(format=FORMAT, models=models, ideal=limits,
                qualifying=[k for k, v in models.items() if not v["failures"]])


def _probe(info, v, grid):
    points = study.tone(grid, tri.curve(info, v))
    return tri.black(info, v, points)


def _matched(info, v, i, direction, pivot, band, before):
    """Offline matching only. Interpolate an edit calibration table and remeasure.

    Runtime setting recovery uses the exact coordinate map at every point.
    An out-of-travel target or inaccurate interpolant supplies no evidence.
    """
    origin = tri.encode(info, v)
    level = origin[0]
    if i == 0:
        room = model.MAX_LEVEL - level if direction > 0 else level
        if room < 1.e-9:
            return []
        step = min(1., room / 2.)
        return [(n, step * n, step * n) for n in (1, 2)]
    if i == 2 and pivot is None and info["kind"] != "baseline":
        return []
    if i == 2 and pivot is not None:
        if info["kind"] == "adaptive":
            # The post-Black derivative cancels at the fixed point. Use
            # the knot tangent itself to avoid straddling a curvature jump.
            base = tri.curve(info, v)[3][-4]
        else:
            flank = pivot * np.array([1. - 1.e-5, 1. + 1.e-5])
            base = np.diff(_probe(info, v, flank))[0]

    def measure(delta):
        point = list(origin)
        point[i] += direction * delta
        moved = tri.decode(info, v, point)
        if i == 1:
            change = (_probe(info, moved, band) - level) / (before - level)
            return direction * float(np.mean(np.log2(change)))
        if pivot is None:
            # Historical Toe deepens the initial slope. It has no contrast pivot.
            return direction * math.log2(tri.curve(info, v)[3][0] / tri.curve(info, moved)[3][0])
        if info["kind"] == "adaptive":
            return direction * math.log2(tri.curve(info, moved)[3][-4] / base)
        return direction * math.log2(np.diff(_probe(info, moved, flank))[0] / base)

    targets = (.1, .2) if i == 1 else (.2, .4)
    samples = [(0., 0.)]
    result = []
    # At an adaptive pivot the physical slope scales exactly by 2**delta.
    # Include the available endpoint for both adaptive edits. A coarse
    # calibration grid must not turn the last fraction of travel into a miss.
    if info["kind"] == "adaptive":
        _, b, t = tri._raw(info, origin)
        room = 3. - direction * (b if i == 1 else t)
        if room <= 1.e-10:
            return []
        if i == 2:
            return [(n, min(target, room), measure(min(target, room))) for n, target in enumerate(targets, 1)
                    if target <= room + 1.e-12]
    else:
        room = 8.
    for delta in np.geomspace(min(.0005, room), room, 68):
        try:
            value = measure(float(delta))
        except ValueError:
            break
        previous, last = samples[-1]
        if value <= previous:
            break
        for size, target in enumerate(targets, 1):
            if previous < target <= value:
                amount = last + (delta - last) * (target - previous) / (value - previous)
                actual = measure(float(amount))
                if abs(actual / target - 1.) <= .02:
                    result.append((size, float(amount), actual))
        if value >= targets[-1]:
            break
        samples.append((value, delta))
    return result


def _ramp(info, v):
    curve = tri.curve(info, v)
    m = curve[0][-3]
    # Define broad shadows using each starting curve before the floor is
    # applied. The test itself follows the same inputs through Black.
    x = np.unique(np.r_[np.geomspace(m * 1.e-7, m, 1025), np.linspace(0., m, 1025), curve[0][:-3]])
    j = study.tone(x, curve)
    exposure = np.log2(np.maximum(mc.nits(j), 1.e-30) / study.REFERENCE)
    band = (exposure >= -9.) & (exposure < -3.)
    if not band.any():
        raise ValueError("Unresolved shadow band")
    return x, j, band, np.linspace(m, 100., 257)


def finite_look(info, row):
    v = row["controls"]
    x, j, band, above = _ramp(info, v)
    y = tri.black(info, v, j)
    before = mc.nits(_probe(info, v, above))
    origin = tri.encode(info, v)
    level = origin[0]
    pivot = tri.pivot(info, v)
    row.update(blocked=0, weak=0, wrong=0, progression=0, spill=0., pivot_j=pivot, edits=[], errors=[])
    leaks, travels = [], []

    def fail(reason, axis, sign, size):
        error = [axis, sign, size, reason]
        if error not in row["errors"]:
            row[reason] += 1
            row["errors"].append(error)

    for i, axis in enumerate(tri.AXES):
        for sign in (-1, 1):
            if i == 0 and (level <= 1.e-9 if sign < 0 else level >= model.MAX_LEVEL - 1.e-9):
                continue
            found = _matched(info, v, i, sign, pivot, x[band], y[band])
            prior = None
            for size in (1, 2):
                match = next((p for p in found if p[0] == size), None)
                if match is None:
                    fail("blocked", axis, sign, size)
                    continue
                _, delta, strength = match
                target = list(origin)
                target[i] += sign * delta
                try:
                    moved = tri.decode(info, v, target)
                except ValueError:
                    fail("blocked", axis, sign, size)
                    continue
                if not np.allclose(tri.encode(info, moved), target, atol=1.e-9, rtol=0.):
                    raise ValueError("Coupled settings did not round-trip")
                motion = sign * (_probe(info, moved, x) - y)
                spill = np.log2(mc.nits(_probe(info, moved, above)) / before)
                row["spill"] = max(row["spill"], float(np.sqrt(np.mean(spill**2))))
                edit = dict(control=axis, direction=sign, size=size, controls=moved, amount=strength,
                            delta=sign * delta)
                oriented = motion
                if i == 0:
                    if abs(motion[0] - strength) > 1.e-9:
                        raise ValueError("Black floor drift")
                    leak = float(np.sqrt(np.mean(motion[band]**2))) / strength
                    bare = model.black(model.design("current"), j, target[0]) - model.black(
                        model.design("current"), j, level)
                    leaks.append((leak, float(np.sqrt(np.mean(bare[band]**2))) / strength))
                elif abs(motion[0]) > 1.e-10:
                    raise ValueError("The black floor moved under another edit")
                if i == 2 and pivot is not None:
                    edit["pivot_j"] = pivot
                    oriented = np.where(x < pivot, -motion, motion)
                    # One intended crossing, with no more than 1% of m drift.
                    crossings = np.flatnonzero((motion[:-1] < 0.) & (motion[1:] >= 0.))
                    valid = [k for k in crossings if x[k + 1] < x[-1] and motion[k + 1:].max() > 1.e-6]
                    if len(valid) == 1:
                        k = valid[0]
                        at = float(x[k] - motion[k] * (x[k + 1] - x[k]) / (motion[k + 1] - motion[k]))
                        edit["pivot_j"] = at
                        oriented = np.where(x < at, -motion, motion)
                    if len(valid) != 1 or abs(edit["pivot_j"] - pivot) > .01 * x[-1]:
                        fail("wrong", axis, sign, size)
                    if min(-motion.min(), motion.max()) < .01:
                        fail("weak", axis, sign, size)
                elif i == 2:
                    oriented = -motion
                if oriented.min() < -1.e-6:
                    fail("wrong", axis, sign, size)
                if oriented.max() < .01:
                    fail("weak", axis, sign, size)
                edit["effect_j"] = float(min(-motion.min(), motion.max())
                                         if i == 2 and pivot is not None else oriented.max())
                if prior is not None and oriented.mean() <= prior.mean():
                    fail("progression", axis, sign, size)
                prior = oriented
                row["edits"].append(edit)
                travels.append(delta / strength)
    row["black_leak"] = float(np.mean([a for a, _ in leaks])) if leaks else 1.
    row["raw_leak"] = float(np.mean([b for _, b in leaks])) if leaks else 0.
    row["travel"] = [min(travels), max(travels)] if travels else None


def finite(item):
    rows = list(item["looks"].values())
    for row in rows:
        finite_look(item["info"], row)
    s = item["summary"]
    s["weakest_effect_j"] = min((e["effect_j"] for r in rows for e in r["edits"]), default=0.)
    s["max_travel"] = max((r["travel"][1] for r in rows if r["travel"]), default=0.)
    s.update(spill=max(r["spill"] for r in rows), black_leak=float(np.mean([r["black_leak"] for r in rows])),
             raw_leak=float(np.mean([r["raw_leak"] for r in rows])))
    for tag in ("blocked", "weak", "wrong", "progression"):
        s[tag] = sum(r[tag] for r in rows)
        if s[tag]:
            item["failures"].append(tag)
    if s["spill"] > .025:
        item["failures"].append("midtones spill")
    if s["black_leak"] >= s["raw_leak"] - 1.e-10:
        item["failures"].append("black spill")


def rank(item):
    s = item["summary"]
    if not item["failures"]:
        return (False, 0., -s["mean_unique"], s["max_overlap"], -s["weakest_effect_j"],
                s["black_leak"], s["spill"], s["max_travel"], item.get("fit", {}).get("mean", 0.))
    penalty = sum((max(s["mean_overlap"] - .80, 0.), max(s["max_overlap"] - .90, 0.),
                   max(.15 - s["mean_unique"], 0.), max(.05 - s["min_unique"], 0.)))
    misses = sum(s[k] for k in ("wrong", "blocked", "weak", "progression"))
    return (bool(item["failures"]), penalty + misses / 130. + max(0., s["black_leak"] - s["raw_leak"]),
            -s["mean_unique"], s["max_overlap"], s["black_leak"], s["spill"], misses,
            (item.get("fit") or {}).get("mean", 0.))


def adaptive(args, key, row, *, confirmed=None):
    starts = {"reset": {}, "mixed": sh.mixed(model.design(key)),
              **{r["grade"]: r["controls"] for r in row["fits"]}}
    base = dict(kind="adaptive", design=key)
    physical_grams = collect(args, key, starts, SPLITS if confirmed else ("train",))
    grams = mapped(base, starts, physical_grams)
    candidates = []
    for info in laws(base, starts, grams) if confirmed is None else [confirmed]:
        item = local(info, starts, grams)
        item["label"] = model.design(key).name
        finite(item)
        candidates.append(item)
    best = min(candidates, key=rank)
    best["compensations"] = [dict(info=r["info"], summary=r["summary"], failures=r["failures"])
                             for r in candidates]
    return best


def screen_part(args):
    state = run.read(args.fits)
    if state["budget"] != "short":
        raise ValueError("Expected paired refits")
    results = {}
    for key in list(state["models"])[1:][args.slot::16]:
        item = adaptive(args, key, state["models"][key])
        fit = state["comparisons"][key]
        item["failures"].extend(fit["reasons"])
        results[key] = dict(fit=fit, **{k: item[k] for k in ("label", "info", "summary", "failures", "compensations")})
    return results


def shortlist(rows, pressure):
    """Do not treat noisy pilot losses as confirmation. Rank proximity to all training gates."""
    def priority(k):
        item = rows[k]
        r = item["fit"]
        fit = max(0., r["mean"] - 5.) / 100. + max(0., r["worst"] - 15.) / 100.
        limit = max(0, r["pressure"] - pressure) / 20.
        ranking = rank(item)
        return (ranking[0], ranking[1] + fit + limit, *ranking[2:], k)

    return sorted(rows, key=priority)[:2]


def screen(args):
    state = run.read(args.fits)
    rows = {}
    for path in args.part:
        part = run.read(path)
        if rows.keys() & part.keys():
            raise ValueError("Duplicate short study design")
        rows.update(part)
    if not state["models"] and not rows:
        return dict(screen={}, next=[])
    if set(rows) != set(model.IDS) or any(row["fit"] != state["comparisons"][k] for k, row in rows.items()):
        raise ValueError("Incomplete shadow screen")
    baseline = state["comparisons"]["current"]
    return dict(reference=baseline, screen=rows, next=shortlist(rows, baseline["pressure"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("exact", "part", "screen"))
    for name in ("chart", "validation", "profile", "primary-grades", "validation-grades",
                 "output-dir", "fits"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--part", type=Path, action="append")
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    value = {"exact": exact, "part": screen_part, "screen": screen}[args.action](args)
    run.save(args.output_dir, value)


if __name__ == "__main__":
    main()
