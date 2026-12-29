"""One adaptive batch from B07 training placements and screens."""
from dataclasses import replace
from itertools import product

from . import b07_model as model


def _parents(selection):
    """Compare each stage to its own S0. A full placement supersedes its sampled screen."""
    candidates = {}
    for stage in ("screen", "placements"):
        rows = selection[stage]
        baseline, = [r for r in rows if r["design"]["shadow_id"] == "current"]
        reference = baseline["limits"]["shadow"]
        floor = .25 * reference["strength"]
        for row in rows:
            d = model.Design.read(row["design"])
            if d.key != row["code"] or row["chart"] != selection["chart"] or d.seed >= 10:
                raise ValueError("Expected matched B07 first-round training rows")
            if not d.geometry_values:
                continue
            s = row["limits"]["shadow"]
            error = row["ratio"] / baseline["ratio"]
            overlap = max(s["overlap"], s["mutual"])
            # Penalize overlap even below the final cutoff. Keep a weak second
            # slider from buying a low hit count simply by doing very little.
            cost = (error + .03 * overlap + .01 * s["exact"] + .003 * s["near"]
                    + .002 * (s["other_flags"] - reference["other_flags"]))
            eligible = s["strength"] >= floor and error <= 1.1 and overlap <= .9
            candidates[d.key] = (not eligible, cost, d.key, d)

    # Give distinct laws and both smoothness choices first pick. If a layout
    # is weak, spend its slot on a second competitive geometry instead.
    ranked = [d for weak, _, _, d in sorted(candidates.values()) if not weak]
    groups = {}
    for d in ranked:
        groups.setdefault((d.shadow_id, d.smooth), []).append(d)
    parents = sorted(ranked, key=lambda d: groups[d.shadow_id, d.smooth].index(d))[:6]
    if len(parents) != 6:
        raise ValueError("Insufficient independent B07 parents for a second batch")
    return [(d, groups[d.shadow_id, d.smooth]) for d in parents]


def proposals(selection):
    """Cross two nearby baseline-slope settings with two continuous layout blends."""
    designs = []
    for parent, group in _parents(selection):
        # Favor a competitive neighbor of the same law. A lone survivor
        # can retreat toward the center of its admissible geometry instead.
        domain = model.Domain(parent)
        a = domain.unit()
        b = a.copy()
        b[-len(parent.geometry_values):] = .5
        if (a == b).all():
            b[-1] = .75
        for d in group:
            if d.geometry_values != parent.geometry_values:
                b = model.Domain(d).unit()
                break
        beta = next((d.beta for d in group if d.beta != parent.beta),
                    2. if parent.beta != 2. else 0.)
        for slope, layout in product((.15, .4), (.15, .45)):
            point, _ = domain.unpack(a + layout * (b - a))
            trial = model.updated(parent, point)
            trial = replace(trial, beta=parent.beta + slope * (beta - parent.beta), seed=10 + len(designs))
            designs.append(trial)
    if len({replace(d, seed=0) for d in designs}) != 24:
        raise ValueError("Duplicate adaptive B07 starting points")
    baseline, = [r for r in selection["screen"] if r["design"]["shadow_id"] == "current"]
    return dict(chart=selection["chart"], designs=[d.fields() for d in designs],
                floor=.25 * baseline["limits"]["shadow"]["strength"])
