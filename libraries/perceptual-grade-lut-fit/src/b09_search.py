"""Allocate the B09 training budget without access to the validation chart."""
import argparse
from dataclasses import replace
import math
from pathlib import Path

from . import alt_order_run as run, b08_model, b09_model as model, b09_screen as screen, b09_starts as starts


WEIGHTS = (.001, .005, .02)


def portfolio(folder, expected, steps):
    rows = [run.read(folder / f"{i}.json") for i in range(len(expected))]
    for seed, row in zip(expected, rows, strict=True):
        d = model.Design.read(row["design"])
        if (row["code"] != d.key or d.key != seed["code"] or row["initial"] != seed["design"]
                or not 0 <= row["iterations"] <= steps or len(row["units"]) != 18
                or len(row["ratios"]) != 18 or not all(0. < x < math.inf for x in row["ratios"])
                or not math.isclose(sum(row["ratios"]) / 18., row["ratio"])):
            raise ValueError(f"Mismatched B09 screen {d.key}")
    return rows


def cost(row):
    p = row["proxy"]
    return (row["ratio"] + .005 * p["exact"] + .001 * p["near"] + .005 * max(0., p["curvature"] - 15.),
            row["code"])


def proposals(rows):
    """Cross competitive laws with partial and full range changes and control ablations."""
    base = model.Design.read(rows[5]["initial"])
    laws = sorted((r for r in rows if r["group"] == "regional"), key=cost)
    best = [base, *(model.Design.read(r["design"]) for r in laws[:3])]
    options = []
    ranges = screen.RANGES
    for i, d in enumerate(best):
        for j, (expand, remove, compression) in enumerate((
                (ranges[:4], (), "base"), (ranges[4:], (), "base"), (ranges, (), "base"),
                (ranges, (), "rational"), (ranges, ("midpoint-density",), "base"),
                (ranges, ("shared-threshold",), "base"))):
            centered = j in (1, 5)
            fade = .125 if j in (2, 4) else .1
            a, b, c = base.saturation[:3]
            levels = (a, b, c, .5 * (1. + c) if centered else 1. - fade, 1.)
            candidate = replace(base, seed=len(options) + len(rows), expanded_ranges=expand, simplified=remove,
                                kappa=d.kappa, authority=d.authority, compression_id=compression, centered=centered,
                                saturation=levels, fade=fade)
            variant = ("Tone and Appearance", "Warp and Output", "All ranges", "All and rational",
                       "No midpoint density", "Shared output threshold")[j]
            options.append(dict(group="combined", label=f"{variant} · {d.key}", code=candidate.key,
                                design=candidate.fields()))
    if len(options) != screen.COMBINED:
        raise ValueError("Missing combination")
    return options


def shortlist(rows):
    """Keep distinct low-cost, low-stop and simple layouts plus the minimal change."""
    chosen = [rows[4]]
    candidates = [r for r in rows[5:] if r["proxy"]["curvature"] <= 20. and r["proxy"]["headroom"] >= 2.]
    floor = min(r["ratio"] for r in candidates)

    def reserve(key, predicate=lambda r: True):
        available = [r for r in candidates if r not in chosen and predicate(r)]
        if available:
            chosen.append(min(available, key=key))

    reserve(lambda r: r["ratio"])
    reserve(lambda r: (r["proxy"]["curvature"], cost(r)))
    reserve(lambda r: (r["proxy"]["count"], cost(r)), lambda r: r["ratio"] <= 1.05 * floor)
    reserve(cost, lambda r: r["group"] == "regional")
    reserve(cost, lambda r: r["group"] == "appearance")
    reserve(cost, lambda r: r["group"] == "shadow")
    reserve(cost, lambda r: r["group"] == "range")
    reserve(lambda r: (r["proxy"]["exact"], r["proxy"]["near"], cost(r)))
    reserve(cost, lambda r: r["group"] == "combined" and not r["design"]["simplified"])
    for row in sorted(candidates, key=cost):
        if len(chosen) == screen.FINALISTS:
            break
        if row not in chosen:
            chosen.append(row)
    if len(chosen) != screen.FINALISTS:
        raise ValueError("Insufficient distinct B09 placements")
    return chosen


def entry(row, weight=0., seed=None):
    d = model.Design.read(row["design"])
    if seed is not None:
        d = replace(d, seed=seed)
    return dict(code=d.key, design=d.fields(), label=row["label"], parent=row["code"], penalty=weight)


def selection(placed):
    """Two strong training-only parents each receive the three explicit penalty weights."""
    first = min(placed, key=cost)
    second = min((r for r in placed if r != first), key=lambda r: (r["proxy"]["exact"], cost(r)))
    return [entry(r) for r in placed] + [entry(r, w, 100 + 3 * j + i)
                                        for j, r in enumerate((first, second)) for i, w in enumerate(WEIGHTS)]


def compact(rows):
    return [{k: v for k, v in row.items() if k != "units"} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "references", "singles", "cross", "placements"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "references", "singles"))
    args = parser.parse_args()
    refs = run.read(args.references)
    code, prior, _ = b08_model.entry(refs, 0)
    if code != starts.S3:
        raise ValueError("Unexpected B09 baseline")
    singles = portfolio(args.singles, screen.singles(prior), 30)
    proposed = proposals(singles)
    result = dict(next=proposed)
    rows = list(singles)
    if args.cross:
        rows.extend(portfolio(args.cross, proposed, 30))
        selected = shortlist(rows)
        result = dict(selected=selected)
        if args.placements:
            placed = portfolio(args.placements, selected, 40)
            result = dict(next=selection(placed), placements=compact(placed), screens=compact(rows))
            rows.extend(placed)
    if any(r["chart"] != refs["chart"] for r in rows):
        raise ValueError("B09 training chart changed")
    run.save(args.output_dir, dict(chart=refs["chart"], **result))


if __name__ == "__main__":
    main()
