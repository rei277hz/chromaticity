"""Photo-weighted EXR study diagnostics and paired comparisons."""
from dataclasses import replace

import numpy as np

from color_tools.color_core import chroma_slope, linear, modcam16
from . import chart_fit, control_model, optimizer, xyz


PARTS = ("fit", "holdout")
REGRESSION_PCT = 5.
FOCUS = ("0 < Y < 0.01", "0.01 ≤ Y < 0.05", "0.5 ≤ S < 0.8", "S ≥ 0.8", "Hue 240–300°",
         "Hue 240–300°, S ≥ 0.5", "Y ≥ 1")


def source_groups(source, *, hue_step=None):
    """Use fixed input bins across all looks so a control cannot change membership."""
    y = source.pixels[:, 1]
    cat = np.asarray(linear.CAT16)
    cam = modcam16.encode_cones(source.pixels @ cat.T / (cat @ xyz.WHITE),
                                reference=xyz.VIEWING_REFERENCE)
    a, b = cam.q[:, 1:].T
    c = np.hypot(a, b)
    denominator = np.hypot(c, chroma_slope.SATURATION_AXIS_SCALE * cam.ja)
    s = np.divide(c, denominator, out=np.zeros_like(c), where=denominator > 0.)
    hue = np.degrees(np.arctan2(b, a)) % 360.
    dark = (y > 0.) & (y < .01)
    groups = {
        "Exact black": np.all(source.pixels == 0., axis=1),
        "0 < Y < 0.01": dark,
        "0.01 ≤ Y < 0.05": (y >= .01) & (y < .05),
        "0.05 ≤ Y < 0.18": (y >= .05) & (y < .18),
        "0.18 ≤ Y < 1": (y >= .18) & (y < 1.),
        "Y ≥ 1": y >= 1.,
        "Y < 0": y < 0.,
        "S < 0.2": s < .2,
        "0.2 ≤ S < 0.5": (s >= .2) & (s < .5),
        "0.5 ≤ S < 0.8": (s >= .5) & (s < .8),
        "S ≥ 0.8": s >= .8,
        "Dark near-neutrals": dark & (s < .2),
        "Dark saturated": dark & (s >= .8),
        "0.05 ≤ Y < 0.18, S ≥ 0.8": (y >= .05) & (y < .18) & (s >= .8),
    }
    for step in (60,) if hue_step is None else (60, hue_step):
        for start in range(0, 360, step):
            groups[f"Hue {start}–{start + step}°"] = (s >= .2) & (hue >= start) & (hue < start + step)
    blue = groups["Hue 240–300°"]
    groups["Hue 240–300°, S ≥ 0.5"] = blue & (s >= .5)
    groups["Hue 240–300°, Y < 0.05"] = blue & (y < .05)
    groups["0.01 ≤ Y < 0.05, S ≥ 0.5"] = groups["0.01 ≤ Y < 0.05"] & (s >= .5)
    for index, name in enumerate(source.regions):
        groups[name] = source.region == index
    return groups


def coverage(source, weights, groups):
    result = chart_fit.coverage(source, weights)
    for part, mask in zip(PARTS, source.halves(), strict=True):
        sorted_mass = np.sort(weights[mask])[::-1]
        result[part].update(max_weight=float(sorted_mass[0]), top_five_mass=float(sorted_mass[:5].sum()))
        bins = {}
        for name, group in groups.items():
            mass = weights[mask & group]
            bins[name] = {"pixels": int(mass.size), "supported": int(np.count_nonzero(mass)),
                          "mass": float(mass.sum())}
        result[part]["groups"] = bins
    return result


def hue_difference(before, after):
    """Signed shortest rotation in degrees. Near-neutral hues are undefined."""
    a, b = before[:, 1:].T
    x, y = after[:, 1:].T
    chromatic = (np.hypot(a, b) >= 1.) & (np.hypot(x, y) >= 1.)
    return np.where(chromatic, np.degrees(np.arctan2(a * y - b * x, a * x + b * y)), np.nan)


def hue_stats(angle, weights):
    supported = np.isfinite(angle) & (weights > 0.)
    if not supported.any():
        return None
    degrees = angle[supported]
    mass = weights[supported]
    return {
        "mass": float(mass.sum()),
        "mean_deg": float(np.average(degrees, weights=mass)),
        "mean_abs_deg": float(np.average(np.abs(degrees), weights=mass)),
    }


def errors(target, coords, weights):
    """Hue's squared chord term is well defined even when one color is neutral."""
    residual = coords - target
    dc = np.linalg.norm(coords[:, 1:], axis=1) - np.linalg.norm(target[:, 1:], axis=1)
    dj = residual[:, 0]
    squared = np.sum(residual**2, axis=1)
    hue2 = np.maximum(0., squared - dj**2 - dc**2)
    angle = hue_difference(target, coords)

    def summarize(mask):
        mass = weights[mask]
        if not np.any(mass):
            return None
        stats = optimizer.statistics(residual[mask], mass)
        stats.pop("worst_vertex")
        total = np.dot(squared[mask], mass)
        components = [np.dot(v[mask], mass) for v in (dj**2, dc**2, hue2)]
        return {
            **stats,
            "mean_dj": float(np.average(dj[mask], weights=mass)),
            "mean_dc": float(np.average(dc[mask], weights=mass)),
            "hue_error": hue_stats(angle[mask], mass),
            "loss_mass": float(total),
            "loss_fractions": {key: float(v / total) if total else 0.
                               for key, v in zip(("lightness", "chroma", "hue"), components, strict=True)},
        }

    return summarize


def breakdown(source, weights, groups, target, coords):
    summarize = errors(target, coords, weights)
    result = {}
    for part, mask in zip(PARTS, source.halves(), strict=True):
        overall = summarize(mask)
        bins = {key: summarize(mask & group) for key, group in groups.items()}
        for stats in bins.values():
            if stats:
                stats["loss_share"] = stats["loss_mass"] / overall["loss_mass"] if overall["loss_mass"] else 0.
        result[part] = {**overall, "groups": bins}
        if bins["Exact black"] is not None:
            result[part]["excluding_black"] = summarize(mask & ~groups["Exact black"])
    return result


def change(before, after):
    if before <= 0.:
        raise ValueError("Relative comparison requires a positive baseline loss")
    return 100. * (after / before - 1.)


def _by_stock(targets):
    by_stock = {}
    for name, target in targets.items():
        by_stock.setdefault(target["stock"], []).append(name)
    return by_stock


def stock_errors(targets):
    """Average per-grade holdout statistics within each stock on shared source bins."""
    result = {}
    for stock, names in _by_stock(targets).items():
        designs = [targets[name]["designs"] for name in names]
        result[stock] = {}
        for key in designs[0]:
            groups = [d[key]["winner"]["holdout"]["groups"] for d in designs]
            result[stock][key] = {
                label: {field: float(np.mean([g[label][field] for g in groups]))
                        for field in ("loss_share", "mean_delta_e", "mean_dj", "mean_dc")}
                for label, stats in groups[0].items() if stats is not None
            }
    return result


def rank(targets, model=control_model, designs=None, *, count=None):
    """Equal target weight regardless of each grade's absolute loss."""
    by_stock = _by_stock(targets)
    ranking = []
    for design in (model.DESIGNS if designs is None else designs):
        changes = {}
        for name, target in targets.items():
            fits = target["designs"]
            baseline = fits[model.BASELINE.key]["winner"]
            winner = fits[design.key]["winner"]
            changes[name] = {part: change(baseline[part]["loss"], winner[part]["loss"])
                             for part in PARTS}
            without_black = baseline["holdout"].get("excluding_black")
            if without_black is not None:
                changes[name]["holdout_excluding_black"] = change(
                    without_black["loss"], winner["holdout"]["excluding_black"]["loss"])

        def average(names):
            return {part: float(np.mean([changes[name][part] for name in names]))
                    for part in next(iter(changes.values()))}

        ranking.append({
            "design": design.key, "changes_pct": changes, "mean_change_pct": average(targets),
            "stock_change_pct": {stock: average(names) for stock, names in by_stock.items()},
            "controls": {mode: int(design.mask(mode).sum()) if count is None else count(design, mode)
                         for mode in ("xyz", "aces")},
            "regressions": [k for k, v in changes.items() if v["holdout"] > REGRESSION_PCT],
        })
    ranking.sort(key=lambda row: (row["mean_change_pct"]["holdout"], row["controls"]["xyz"]))
    seen = set()
    for row in ranking:
        count = row["controls"]["xyz"]
        row["best_at_count"] = count not in seen
        seen.add(count)
    return ranking


def finalists(ranking, baseline):
    """Keep the best smaller design visible even if the full design wins."""
    limit = next(row["controls"]["xyz"] for row in ranking if row["design"] == baseline)
    best = ranking[0]
    threshold = (100. + best["mean_change_pct"]["holdout"]) * 1.05
    near = [r for r in ranking if 100. + r["mean_change_pct"]["holdout"] <= threshold]
    return {
        "best": best["design"],
        "best_smaller": next(r["design"] for r in ranking if r["controls"]["xyz"] < limit),
        "simplest_within_5pct": min(near, key=lambda r: r["controls"]["xyz"])["design"],
    }


def projected_share(vector, alternatives):
    """Fraction of a small move's squared UCS displacement in the other controls' span."""
    energy = vector @ vector
    if energy <= 1.e-20:
        return None
    coefficients = np.linalg.lstsq(alternatives, vector, rcond=1.e-8)[0]
    residual = vector - alternatives @ coefficients
    return float(np.clip(1. - (residual @ residual) / energy, 0., 1.))


def start_sensitivity(targets, design, baseline):
    """Reselect both winners on training after leaving out each matched start."""
    def score(target, key, omit):
        entry = target["designs"][key]
        choices = [entry.get("reset", target["reset"]), *(r for r in entry["starts"] if r["start"] != omit)]
        return min(choices, key=lambda r: r["fit"]["loss"])["holdout"]["loss"]

    count = len(next(iter(targets.values()))["designs"][design]["starts"])
    return [float(np.mean([change(score(t, baseline, omit), score(t, design, omit))
                           for t in targets.values()])) for omit in range(count)]


def contributions(targets, baseline):
    """Express residual components as percentages of each look's baseline loss."""
    def parts(stats):
        total = stats["loss_mass"]
        groups = stats["groups"]
        return {
            **{name: total * share for name, share in stats["loss_fractions"].items()},
            **{name: groups[name]["loss_mass"] if groups[name] else 0. for name in FOCUS},
        }

    result = {}
    for part in PARTS:
        rows = {}
        for target in targets.values():
            designs = target["designs"]
            scale = 100. / designs[baseline]["winner"][part]["loss_mass"] / len(targets)
            for key, design in designs.items():
                row = rows.setdefault(key, {})
                for label, value in parts(design["winner"][part]).items():
                    row[label] = row.get(label, 0.) + scale * value
        result[part] = rows
    return result


def _paired_designs(model, parents):
    # Compare round-one responses only at the shoulder settings both support.
    for label, field, before, after in model.FACTORS:
        pairs = []
        for design in model.DESIGNS:
            if getattr(design, field) == before:
                alternate = replace(design, **{field: after})
                if alternate in model.DESIGNS:
                    pairs.append((design, alternate))
        yield label, pairs

    if parents:
        # Include both original parents. The second round reuses these fits.
        groups = model.followup(parents)
        followup = [d for group in groups.values() for d in group]
        followup += [d for d in model.DESIGNS if d.key in parents]
        for label, field, after in (("Link Warp axes", "simple", True),
                                    ("Color follows contrast", "follow", True),
                                    ("Replace parent shoulder with Print", "shoulder", "print")):
            yield label, [(d, replace(d, **{field: after}))
                          for d in followup if getattr(d, field) != after]


def comparisons(targets, model=control_model, parents=None):
    """Change one factor, keeping all other design choices and start IDs matched."""
    return compare_pairs(targets, _paired_designs(model, parents))


def compare_pairs(targets, comparisons):
    result = {}
    for label, changes in comparisons:
        pairs = []
        for design, alternate in changes:
            for name, target in targets.items():
                a, b = (target["designs"][d.key] for d in (design, alternate))
                row = {"target": name, "before": design.key, "after": alternate.key}
                for part in PARTS:
                    paired = [change(x[part]["loss"], y[part]["loss"])
                              for x, y in zip(a["starts"], b["starts"], strict=True)]
                    row[part] = {
                        "winner_pct": change(a["winner"][part]["loss"], b["winner"][part]["loss"]),
                        "starts_pct": paired,
                    }
                pairs.append(row)
        summary = {}
        for part in PARTS:
            winners = np.array([pair[part]["winner_pct"] for pair in pairs])
            starts = np.array([pair[part]["starts_pct"] for pair in pairs])
            summary[part] = {
                "mean_winner_pct": float(winners.mean()), "median_winner_pct": float(np.median(winners)),
                "wins": int((winners < 0).sum()), "total": len(winners),
                "median_start_pct": float(np.median(starts)),
                "start_wins": int((starts < 0).sum()), "start_total": int(starts.size),
            }
        result[label] = {"summary": summary, "pairs": pairs}
    return result
