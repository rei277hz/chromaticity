"""Training-only landmark grid search. Preserve input nits and actual Black lift."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_run as run, alt_tone, b02_tone, control_curvature, control_hue_select as hue, f9_place
from . import jmh_grid as grid, jmh_place, jmh_screen, pg01_spec as spec
from . import ok_model, pg012_chart as model, pg012_chart_place as place, pg012_fixtures as fixtures, pg012_spec


GROUPS = ((0, 1), (3, 4, 5), (11, 9, 10, 12), (7, 14), (8,))
ACTIVE = (*grid.ACTIVE, 14)


def step(i, level):
    return (5., 1., .5)[level] if i == 14 else grid.step(i, level)


def point(v, chart=spec):
    return tuple(math.log2(chart.nits(x) / spec.REFERENCE) if i in grid.EV else x for i, x in enumerate(v))


def native(p, chart=spec):
    return tuple(chart.neutral(203. * 2.**x) if i in grid.EV else x for i, x in enumerate(p))


@partial(jax.jit, static_argnames=("space",))
def lift_room(v, space="cam"):
    """A neutral ramp that cannot reach the broad lift at reset or mixed cannot qualify."""
    target = jnp.array([0., v[0], v[1], 100., v[2]])
    nits = ok_model.nits(v[:3], space)
    neutral = partial(ok_model.neutral, space=space)
    band = neutral(203. * jnp.exp2(jnp.linspace(-9., -3., 97, endpoint=False)))

    def reach(settings):
        inputs = nits * jnp.exp2(jnp.array([-settings.get(model.TOE, 0.), settings.get("input_midtones_ev", 0.),
                                             settings.get("input_highlights_ev", 0.)]))
        theta = jnp.zeros(len(model.PG.reset)).at[9:12].set(inputs)
        theta = theta.at[alt_tone.FIT].set(settings.get("midtone_contrast", 0.))
        theta = theta.at[model.cam.CONTRAST].set(settings.get("white_contrast", 0.))
        def spline(t):
            return model.jmh.prepare(t, target, neutral=neutral)
        x = b02_tone.remap(band, spline(theta), model.PG.family, inverse=True)
        lifted = spline(theta.at[9].set(spec.SOURCE_LIMITS["low_midtones"][0]))
        y = b02_tone.remap(x, lifted, model.PG.family)
        level = settings.get(model.BLACK, 0.)
        def above_black(j):
            return model.f9_model.black_j(model.PG, j, level, model.endpoint(v[14], v[7], level), 0.) - level
        return jnp.mean(jnp.log2(above_black(y) / above_black(band)))

    return jnp.minimum(reach({}), reach(fixtures.mixed()))


def legal(v, domain, minimum):
    if not domain.valid(v) or v[7] < minimum or not domain.minimum < v[14] < v[7]:
        return False
    return all(grid._inside(i, v, domain.inner) for i in grid.ACTIVE)


def record(p, level, chart=spec):
    fine, refined = [], []
    for i in ACTIVE:
        if i in grid.EV and p[i] == grid.GREY:
            continue
        if grid._snap(p[i], step(i, level)) != p[i]:
            raise ValueError("Off-grid landmark")
        if grid._snap(p[i], step(i, 0)) != p[i]:
            fine.append(place.NAMES[i])
            if grid._snap(p[i], step(i, 1)) != p[i]:
                refined.append(place.NAMES[i])
    return dict(positions=native(p, chart), level=level, fine=fine, refined=refined, grey=grid.GREY in p,
                curvature=grid._curvature(p))


def nearest(start, level, domain, minimum, chart=spec):
    """Branch and bound within ordered blocks, in squared grid ticks."""
    v = list(start)
    for block in GROUPS:
        best = None

        def visit(n, cost, prefix):
            nonlocal best
            if n == len(block):
                best = cost, prefix
                return
            i = block[n]
            lo, hi = (domain.minimum, v[7]) if i == 14 else domain.inner.interval(i, v)[:2]
            if i == 7:
                lo = max(lo, minimum)
            if i in grid.EV:
                lo, hi = [math.log2(chart.nits(x) / 203.) for x in (lo, hi)]
            stride = step(i, level)
            center = point(start, chart)[i]
            ticks = [grid._tick(k, stride) for k in range(math.ceil(lo / stride), math.floor(hi / stride) + 1)]
            for value in sorted(ticks, key=lambda t: abs(t - center)):
                distance = cost + ((value - center) / stride)**2
                if best and distance >= best[0]:
                    break
                v[i] = chart.neutral(203. * 2.**value) if i in grid.EV else value
                if (lo < value < hi if i == 14 else grid._inside(i, v, domain.inner)):
                    visit(n + 1, distance, (*prefix, v[i]))

        visit(0, 0., ())
        if best is None:
            raise ValueError("No legal rounded block")
        for i, x in zip(block, best[1], strict=True):
            v[i] = x
    if not legal(v, domain, minimum):
        raise ValueError("Nearest layout violates native bounds")
    return tuple(grid._snap(x, step(i, level)) if i in ACTIVE else x for i, x in enumerate(point(v, chart)))


class Screen:
    def __init__(self, source, units, rows, penalties, expansion, workers, variant):
        self.program = model.design(variant)
        self.source = source
        self.layout = place.Layout(expansion, True)
        self.penalties = penalties
        self.workers = min(workers, len(rows))
        self.scales = None
        self.rows, self.points = [], []
        for unit, (mode, _, (scene, target, mass), ref) in zip(units, rows, strict=True):
            # Decode uses the host's reset coordinates inside the compiled loss.
            if np.shape(unit) != self.program.origin.shape:
                raise ValueError("Invalid Grade vector for warm transfer")
            idx, weights = control_curvature.sample(mass, jmh_screen.SAMPLES)
            data = scene[idx], target[idx], weights
            self.rows.append((mode, unit, data, ref))
            self.points.append((mode, hue.encode_destinations(unit, hue.study.CENTERS), f9_place._blocks(data), ref))

    def scores(self, values):
        values = np.asarray(values)

        def grade(row):
            mode, unit, blocks, ref = row
            return [float(f9_place._loss(jmh_screen.transfer(unit, self.source, v), v, blocks, mode, self.program,
                                         False, coordinates=place.coordinates)) / ref for v in values]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return np.mean(list(pool.map(grade, self.points)), axis=0)

    def adjust(self, v):
        rows = [(mode, jmh_screen.transfer(z, self.source, v), data, ref) for mode, z, data, ref in self.rows]
        _, info = place.joint(rows, model.design(self.program.variant, v), jmh_screen.STEPS, self.workers, self.penalties,
                              self.layout, fixed=True, scales=self.scales)
        self.scales = info["scales"]
        return info["ratio"]


def search(start, level, domain, minimum, screen):
    space = screen.program.space
    chart = pg012_spec if space == "jmh" else spec
    positions = partial(native, chart=chart)
    origin = nearest(start, level, domain, minimum, chart)
    pool, seen = {}, set()

    def add(points, *, nearest_only=False):
        options = sorted(p for p in set(points) - seen if legal(positions(p), domain, minimum))
        options = [p for p in options if nearest_only or float(lift_room(np.array(positions(p)), space)) >= .2]
        if not options:
            return
        seen.update(options)
        scores = screen.scores([positions(p) for p in options])
        if not np.all(np.isfinite(scores)):
            raise ValueError("Nonfinite grid score")
        for raw, p in sorted(zip(scores, options, strict=True))[:grid.WIDTH]:
            pool[p] = dict(record(p, level, chart), nearest=p == origin, ratio=float(raw),
                           adjusted=screen.adjust(positions(p)), lift_room=float(lift_room(np.array(positions(p)), space)))

    add({origin}, nearest_only=True)
    # Search past the nearest tick when placement consumed the entire positive Toe range.
    for mid in (origin[1], grid.GREY):
        add(grid._move(origin, (0, 1), (ev, mid)) for ev in np.arange(-17., -6., step(0, level)))
    for _ in range(2):
        for group in GROUPS:
            proposals = set()
            usable = [p for p in pool if pool[p]["lift_room"] >= .2]
            for p in sorted(usable, key=lambda p: (pool[p]["adjusted"], p))[:grid.WIDTH]:
                choices = []
                for i in group:
                    stride = step(i, level)
                    k = math.floor(p[i] / stride + .5)
                    values = {grid._tick(n, stride) for n in (k - 1, k, k + 1)}
                    if i in grid.EV and abs(p[i] - grid.GREY) <= stride:
                        values.add(grid.GREY)
                    choices.append(values)
                proposals.update(grid._move(p, group, v) for v in product(*choices))
            add(proposals)
    return dict(count=len(seen), candidates=list(pool.values()))


def choose(studies, refine=False):
    pool = sorted((r for s in studies for r in s["candidates"]
                   if r["lift_room"] >= .2 and (not refine or r["refined"])),
                  key=lambda r: (r["adjusted"], r["curvature"], r["positions"]))
    picks = []

    def take(options):
        for r in options:
            if all(other["positions"] != r["positions"] for other in picks):
                picks.append(r)
                break

    if not refine:
        for level in (0, 1):
            take(r for r in pool if r["level"] == level and r["nearest"])
            take(r for r in pool if r["level"] == level)
        take(r for r in pool if r["grey"])
        take(sorted(pool, key=lambda r: r["curvature"]))
    for r in pool:
        if len(picks) >= 6:
            break
        take([r])
    return picks


def shadow_alternatives(picks, domain):
    """Keep the proven Black support and Toe placement in contention.

    Training ranks fits without measuring Black/Toe independence. Give the
    two grids a matched control using the prior shadow geometry, and keep
    a version with the refitted Tone anchors and prior Black support only.
    """
    extra = []
    for level, keep_tone in ((0, True), (1, True), (1, False)):
        source = next((r for r in picks if r["level"] == level), None)
        if source is None:
            continue
        p = list(point(source["positions"], pg012_spec))
        for i in grid.EV:
            p[i] = grid.GREY if abs(p[i]-grid.GREY) < 1.e-10 else grid._snap(p[i], step(i, level))
        if keep_tone:
            p[0], p[1] = -13.25, grid.GREY
        p[7], p[14] = pg012_spec.BLACK_ENDPOINT, pg012_spec.BLACK_START
        item = record(p, 1, pg012_spec)
        v = item["positions"]
        if legal(v, domain, 0.) and all(not np.allclose(v, r["positions"], rtol=0., atol=1.e-10)
                                      for r in picks + extra):
            extra.append(dict(item, prior_shadow="Tone and Black" if keep_tone else "Black"))
    return extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    jmh_place.options(p)
    p.add_argument("--fixed", type=Path, required=True)
    p.add_argument("--refine", type=Path)
    p.add_argument("--part", type=Path, action="append")
    p.add_argument("--index", type=int)
    args = p.parse_args()
    fixed = run.read(args.fixed)
    args.space = fixed["space"]
    if args.space not in ("cam", "pg013") or not fixed["fixed"]:
        raise ValueError("Expected a fixed-peak placement")
    base = dict(space=args.space, inputs=fixed["inputs"], expansion=fixed["expansion"])
    prior = run.read(args.refine) if args.refine else None
    if prior and prior["selected"] is not None:
        run.save(args.output_dir, dict(base, next=[], skipped=True))
        return
    if args.part:
        studies = [run.read(k) for k in args.part]
        if len(studies) != 2 or any(s["inputs"] != base["inputs"] or s["space"] != args.space for s in studies):
            raise ValueError("Mismatched screens")
        picks = choose(studies, bool(prior))
        if args.space == "pg013" and not prior:
            domain = place.Domain(model.design(args.space), fixed["expansion"], True)
            picks += shadow_alternatives(picks, domain)
        run.save(args.output_dir, dict(base, next=picks, trials=studies))
        return
    workers = run.pin(args.index, 4)
    rows, inputs, penalties = place.training(args)
    if fixed["inputs"] != inputs:
        raise ValueError("Unmatched grade files")
    if prior:
        r = prior["models"][prior["ranking"][args.index % len(prior["ranking"])]]
        start = r["positions"]
        units = [r["fits"][item["grade"]]["optimizer"]["fit"]["unit"] for item in inputs]
    else:
        start, units = (fixed["next"][0][k] for k in ("positions", "units"))
    domain = place.Domain(model.design(args.space), fixed["expansion"], True)
    minimum = max(z[alt_black.LEVEL] for z in units) * start[7]
    screen = Screen(start, units, rows, penalties, fixed["expansion"], workers, args.space)
    study = search(start, 2 if prior else args.index, domain, minimum, screen)
    run.save(args.output_dir, dict(base, **study))


if __name__ == "__main__":
    main()
