"""Select from the visibility screen, keeping the conditions of both arms comparable."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from . import study


def collect(folder):
    sources = {}
    shared = None
    for path in sorted(folder.glob("*/summary.json")):
        data = json.loads(path.read_text())
        inputs = data.pop("sources")
        if (shared is not None and data != shared) or sources.keys() & inputs.keys():
            raise ValueError("Duplicate source or inconsistent render pipeline")
        shared = data
        sources.update(inputs)
    if len(sources) != 104 or not set(study.CHARTS) <= sources.keys():
        raise ValueError("Expected 100 photographs and four charts")
    return shared, sources


def candidates(sources):
    for name, data in sorted(sources.items()):
        content = "chart" if name in study.CHARTS else "photo"
        for r in data["eligible"]:
            if content == "chart" and r["density"] != 0.:
                continue
            if not study.eligible(r["frame"], r["local"]):
                raise ValueError("Unexpected ineligible pair")
            yield dict(r, source=name, content=content, range=study.dynamic_range(r["view"]),
                       arm=study.MATCHES[r["match"]][2])


def slots():
    for dr in ("SDR", "HDR"):
        for content in ("photo", "chart"):
            for d in study.DENSITIES if content == "photo" else (0.,):
                for i in range(len(study.MATCHES)):
                    yield dr, content, d, i


def select(sources):
    pool = defaultdict(dict)
    for r in candidates(sources):
        key = r["range"], r["content"], r["density"], r["match"]
        pool[key][r["source"], r["view"], r["gamut"]] = r

    # Pair the two arms on exactly the same input, gamut, view and density
    # when both clear the screen. A shared comparison is scheduled only once.
    jobs = []
    for dr, content, density, match in slots():
        group = (dr, content, density)
        options = pool[*group, match]
        if match in (1, 2):
            other = pool[*group, match + 2]
            both = sorted(options.keys() & other.keys())
            if both:
                jobs.append([(options[k], other[k]) for k in both])
                continue
        if match in (3, 4) and options.keys() & pool[*group, match-2].keys():
            continue
        if options:
            jobs.append([(r,) for r in options.values()])

    usage, views, spaces = Counter(), Counter(), Counter()
    selected = []
    for choices in sorted(jobs, key=len):
        def cost(group):
            r = group[0]
            dr, source, g, v = (r[k] for k in ("range", "source", "gamut", "view"))
            # Resolve scarce cells first, then spread the remaining ones.
            return (3*usage[dr, source] + usage[source] + spaces[dr, g] + views[dr, v],
                    -min(max(x["frame"]/.005, x["local"]/.5) for x in group), source, g, v)

        for r in min(choices, key=cost):
            dr, source = r["range"], r["source"]
            usage[dr, source] += 1
            usage[source] += 1
            spaces[dr, r["gamut"]] += 1
            views[dr, r["view"]] += 1
            selected.append(dict(r, id=len(selected)))
    coverage = [dict(range=dr, content=c, density=d, match=i, available=len(pool[dr, c, d, i]))
                for dr, c, d, i in slots()]
    return selected, coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    shared, sources = collect(args.screen)
    selected, coverage = select(sources)
    if not selected:
        raise ValueError("No evident comparisons")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(
        dict(**shared, selected=selected, coverage=coverage), indent=2, allow_nan=False))
    lines = ["# PG-Repair-001 · Visibility", "",
             f"{len(selected)} primary comparisons qualify from {len(sources)} scenes.",
             "Each row counts eligible input, gamut and view combinations. Charts use zero Density.", "",
             "| Range | Content | Density | Pair | Eligible |", "|---|---|---:|---|---:|"]
    for r in coverage:
        a, b, _ = study.MATCHES[r["match"]]
        lines.append(f"| {r['range']} | {r['content']} | {r['density']} | {a} / {b} | {r['available']} |")
    lines += ["", "| Scene | Pixels | Negative J | J = 0 | Above 10,000 nits |", "|---|---:|---:|---:|---:|"]
    for name, data in sorted(sources.items()):
        c = data["counts"]
        w, h = data["size"]
        lines.append(f"| {name} | {w*h} | {c['negative_j']} | {c['zero_j']} | {c['above_10000']} |")
    (args.output_dir / "coverage.md").write_text("\n".join(lines)+"\n")
