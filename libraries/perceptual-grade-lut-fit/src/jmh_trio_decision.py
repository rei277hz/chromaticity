"""Freeze the qualified controls and labeled-only examples after independent confirmation."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])

import numpy as np
from . import alt_order_run as run, jmh_control_study as control, jmh_probes as probes, jmh_shadow as sh
from . import jmh_trio as tri, jmh_trio_model as model, jmh_trio_study as study


def check_replay(models):
    """Coordinatization is allowed to change edits, never the frozen pixel response."""
    d = model.design("current")
    records = {}
    for look, original in models["baseline"]["looks"].items():
        v = original["controls"]
        replay = [v]
        for item in models.values():
            info = item["info"]
            if item["looks"][look]["controls"] != v:
                raise ValueError("Changed starting parameters")
            replay.append(tri.decode(info, v, tri.encode(info, v)))
        error = max(abs(row.get(k, 0.) - v.get(k, 0.)) for row in replay for k in study.physical("current"))
        theta = np.stack([sh.parameters(d, row) for row in replay])
        opened, undo = map(np.asarray, control._roundtrip(d, theta))
        changed = float(np.max(np.abs(opened - opened[0]) / (1. + np.abs(opened[0]))))
        inverse = np.max(np.abs(undo - probes._RAMPS) / (1. + np.abs(probes._RAMPS)), axis=(1, 2))
        if (not np.isfinite([changed, error, *inverse]).all() or error > 1.e-9 or changed > 2.e-8
                or inverse.max() > max(2.e-8, inverse[0] * 1.01)):
            raise ValueError("Frozen pixel replay failed")
        records[look] = dict(controls=error, pixels=changed, inverse=float(inverse.max()))
    return records


def choose(models):
    exact = [k for k, row in models.items() if k != "baseline" and row["design"] == "current"]
    refits = [k for k, row in models.items() if row["design"] != "current"]
    def priority(k):
        return (*study.rank(models[k]), k)
    passing = sorted((k for k in exact + refits if not models[k]["failures"]), key=priority)
    # Empty slots may show near misses, never in the blind pool.
    preview = list(dict.fromkeys(["baseline", *passing[:2], *sorted(exact, key=priority)[:1],
                                  *sorted(refits, key=priority)]))[:4]
    return passing, preview


def example(screen, selected):
    """Expose a useful tradeoff without promoting an unsuccessful pilot."""
    examples = [k for k, item in screen.items()
                if k not in selected and item["fit"]["reasons"] and item["failures"] == item["fit"]["reasons"]]
    return min(examples, key=lambda k: (screen[k]["fit"]["mean"], k), default=None)


def finite_overlap(args, item):
    """Replay the actual Small/Large edits against their own originals.

    Compare each available pair at the same direction and strength.
    Keep missing edits out of the denominator, never as zero overlap.
    """
    d = model.design(item["design"])
    first = next(name for name in item["looks"] if name not in ("reset", "mixed"))
    results = {}
    for name, row in item["looks"].items():
        grade = first if name in ("reset", "mixed") else name
        scene, mass, _ = control.samples(args, grade, "validation")
        base = sh.parameters(d, row["controls"])
        settings = [base] * 13
        for edit in row["edits"]:
            k = (edit["direction"] + 1) + edit["size"] - 1
            settings[1 + 3 * k + tri.AXES.index(edit["control"])] = sh.parameters(d, edit["controls"])
        rendered = np.asarray(probes._render_changes(d, np.stack(settings), scene)[-1])
        if not np.isfinite(rendered).all():
            raise ValueError("Nonfinite bracket replay")
        changes = (rendered[1:] - rendered[0]).reshape(4, 3, len(scene), 3)
        results[name] = []
        for change in changes:
            gram = study._gram(change, mass)
            norm = np.sqrt(np.diag(gram))
            results[name].append([float(abs(gram[a, b]) / (norm[a] * norm[b]))
                                  if min(norm[a], norm[b]) > 1.e-12 else None
                                  for a, b in zip(*study.PAIRS, strict=True)])
    return results


def decide(args):
    exact, shortlist, fits, replay = map(run.read, (args.exact, args.screen, args.fits, args.replay))
    models = exact["models"]
    selected = shortlist["next"]
    if (exact["format"] != study.FORMAT or fits["budget"] != "full"
            or bool(selected) == bool(exact["qualifying"])
            or exact["qualifying"] != [k for k, m in models.items() if not m["failures"]]
            or list(fits["models"]) != (["current", *selected] if selected else [])
            or replay["decision_sha256"] != sha256(args.fits.read_bytes()).hexdigest()):
        raise ValueError("Decision, shortlist, fits or confirmation disagree")
    checks = check_replay(models)
    for key in selected:
        info = shortlist["screen"][key]["info"]
        if info["design"] != key:
            raise ValueError("Changed compensation after training")
        item = study.adaptive(args, key, fits["models"][key], confirmed=info)
        item["fit"] = fits["comparisons"][key]
        item["failures"].extend(item["fit"]["reasons"])
        models[key] = item
    passing, preview = choose(models)
    diagnostic = example(shortlist["screen"], selected) if not passing else None
    if diagnostic:
        short = run.read(args.short)
        row = shortlist["screen"][diagnostic]
        if short["budget"] != "short" or short["comparisons"][diagnostic] != row["fit"]:
            raise ValueError("Mismatched short-fit example")
        item = study.adaptive(args, diagnostic, short["models"][diagnostic], confirmed=row["info"])
        item["label"] += " · short fit only"
        item["failures"].extend(row["fit"]["reasons"])
        models[diagnostic] = item
        preview.append(diagnostic)
    brackets = {k: finite_overlap(args, models[k]) for k in preview}
    return dict(format=study.FORMAT, models=models, ideal=exact["ideal"], passing=passing,
                preview=preview, screen=shortlist["screen"], replay=replay["replay"], frozen=checks,
                brackets=brackets, diagnostic=diagnostic,
                geometry={k: v["geometry"] for k, v in replay["models"].items()},
                accuracy={k: v["totals"] for k, v in replay["models"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "validation", "profile", "primary-grades", "validation-grades",
                 "output-dir", "exact", "screen", "fits", "short", "replay"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, decide(args))
