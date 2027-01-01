"""Screen and confirm learned and analytic automatic shadow tangents."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    allowed = cpu.partitions(11, 11, cpus_per_worker=1)
    os.sched_setaffinity(0, allowed[early.parse_known_args()[0].lane % len(allowed)])

from . import alt_order_run as run, jmh_black_toe_model as model, jmh_duo_probe as probe
from . import jmh_duo_fit_data, jmh_result, jmh_shadow_decision, jmh_shadow_replay


def priority(item):
    fit = item["fit"]
    report = item["probe"]
    summary = report["summary"]
    return (bool(item["failures"]), item["penalty"], report["penalty"],
            summary["max_overlap"], -summary["mean_unique"], fit["mean"])


def measure(args, data, full):
    ids = list(data["models"])[args.lane::4 if full else 11]
    rows = {}
    for key in ids:
        fit = data["models"][key]
        m = probe.evaluate(args, key, fit["fits"], full=full, toe=args.toe)
        f = fit["fit"]
        penalty = (max(0., f["mean"] - 5.) + max(0., f["worst"] - 15.)) / 100.
        penalty += max(0, f["pressure"] - data["models"]["current"]["fit"]["pressure"]) / 20.
        row = dict(m)
        if not full:
            # Avoid retaining individual chart samples and matching profiles for all 21 curves.
            del row["looks"]
        item = dict(fit, probe=row, failures=f["reasons"] + m["failures"],
                    penalty=float(penalty + m["penalty"]))
        if full:
            d = model.design(key)
            # Replay the independently measured 512 chart as well as the stored inverse.
            pairs = [(args.primary_grades / (r["grade"] + ".exr"),
                      args.validation_grades / (r["grade"] + ".exr")) for r in fit["fits"]]
            digest = sha256(args.fits.read_bytes()).hexdigest()
            item["replay"] = jmh_shadow_replay.replay_design(
                SimpleNamespace(**(vars(args) | {"grades": pairs})),
                dict(fit, landmarks=jmh_shadow_decision.landmarks(d)), data, digest, d)
        else:
            del item["fits"]
        rows[key] = item
    return rows


def candidates(rows):
    # Separate a candidate close to *all* the gates from any candidate
    # showing that the gesture can work, even if that curve fits poorly.
    keys = [k for k in rows if k != "current"]
    order = sorted(keys, key=lambda k: (*priority(rows[k]), k))
    best = order[0]
    eligible = [k for k in order if not rows[k]["failures"]]
    if len(eligible) > 1:
        return eligible[:2]
    others = [k for k in order if k != best]
    near = min(others, key=lambda k: (rows[k]["probe"]["penalty"],
                                      rows[k]["penalty"], rows[k]["fit"]["mean"], k))
    return [best, near]


def toe_candidates(rows):
    """Keep an exact Round 002 path, plus two different automatic response laws."""
    if set(rows) != {"current", *model.TOE_IDS}:
        raise ValueError("Missing Toe screen rows")

    def rank(k):
        r = rows[k]
        # Within equal gate excess, prefer fewer failures and smaller holdout loss.
        return (bool(r["failures"]), r["penalty"], len(r["failures"]),
                r["fit"]["mean"], r["fit"]["worst"], k)

    exact = min((k for k in model.TOE_IDS if model.design(k).law == "secant"), key=rank)
    remaining = [k for k in model.TOE_IDS if model.design(k).law != "secant"]
    best = min(remaining, key=rank)
    compact = min((k for k in remaining if model.design(k).endpoint < 45
                   and model.design(k).law != model.design(best).law), key=rank)
    return [exact, best, compact]


def finish(args, data, full):
    rows = {}
    for path in args.part:
        part = run.read(path)
        if rows.keys() & part.keys():
            raise ValueError("Duplicate shadow study design")
        rows.update(part)
    if rows.keys() != data["models"].keys():
        raise ValueError("Missing shadow study design")
    rows = {key: rows[key] for key in data["models"]}
    if not full:
        if args.toe:
            return dict(models=rows, next=toe_candidates(rows))
        return dict(models=rows, next=candidates(rows), calibration=model.brightness.calibration())
    digest = sha256(args.fits.read_bytes()).hexdigest()
    replay = {k: row.pop("replay") for k, row in rows.items()}
    if any(record["decision"] != digest or record["id"] != k
           or record["inputs"] != replay["current"]["inputs"] for k, record in replay.items()):
        raise ValueError("Changed replay settings or inputs")
    numbers = jmh_result.merge_replays(replay, reference="current")
    screen = run.read(args.screen)
    chosen = toe_candidates(screen["models"]) if args.toe else [
        *screen["next"], *jmh_duo_fit_data.falloff(screen)]
    if list(rows) != ["current", *chosen] or args.toe and screen["next"] != chosen:
        raise ValueError("Changed two-control shortlist")
    # Independent 512 fit loss and inverse precision are reported separately.
    passing = sorted((k for k, row in rows.items() if k != "current" and not row["failures"]),
                     key=lambda key: priority(rows[key]))
    result = dict(models=rows, passing=passing, short=screen, replay=numbers,
                  uniform={k: r["model"]["totals"]["both"]["uniform_validation"]["mix"] for k, r in replay.items()})
    if args.toe:
        # Compare against the independently fitted 30 J Brightness model. Reference
        # pixels and stored settings must agree even though the edit paths differ.
        prior = run.read(args.brightness)
        if (rows["current"]["fits"] != prior["models"]["current"]["fits"]
                or prior["models"]["fixed-30"]["layout"] != rows["current"]["layout"]):
            raise ValueError("Incompatible Brightness reference")
        result["brightness"] = prior["models"]["fixed-30"]
        result["brightness_replay"] = prior["replay"]["totals"]
        comparator = result["brightness"]["probe"]
        for look in comparator["looks"].values():
            # The previous study measured only matched broad edits. Give the
            # comparator the same initial-slope requests as the Toe candidates.
            edits = probe.finite(model.design("fixed-30"), look["controls"], toe=True)
            look["toe_steps"] = edits["toe_steps"]
        comparator["summary"]["toe_steps"] = probe._toe_summary(comparator["looks"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("short", "screen", "full", "final"))
    for key in ("output-dir", "chart", "profile", "validation", "fits", "screen",
                "primary-grades", "validation-grades", "brightness"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "fits"))
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--toe", action="store_true")
    parser.add_argument("--part", type=Path, action="append")
    args = parser.parse_args()
    full = args.action in ("full", "final")
    data = run.read(args.fits)
    if data["budget"] != ("full" if full else "short"):
        raise ValueError("Unexpected fit budget")
    worker = finish if args.action in ("screen", "final") else measure
    run.save(args.output_dir, worker(args, data, full))


if __name__ == "__main__":
    main()
