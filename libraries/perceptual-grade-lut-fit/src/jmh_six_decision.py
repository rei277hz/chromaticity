"""Report photographic control independence separately from signed AP1 safety."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

from . import alt_order_run as run, jmh_result, jmh_shadow_select as select, jmh_six_model as model


def combine(paths):
    keys = (model.BASE, model.CONTINUOUS, *model.TAILS)
    results = {r["id"]: r for r in map(run.read, paths)}
    if len(paths) != len(keys) or set(results) != set(keys):
        raise ValueError("Missing or duplicate Study 006 design")
    baseline = results[model.BASE]
    if any(r["inputs"] != baseline["inputs"] or r["model"]["id"] != key for key, r in results.items()):
        raise ValueError("Unmatched study inputs")
    models = {key: results[key]["model"] for key in keys}
    for row in models.values():
        # Reuse the same per-grade calculation even for transferred fits,
        # whose travel status is already frozen in the original summary.
        comparison = select.summary([dict(r, travel_status={}) for r in row["fits"]], models[model.BASE]["fits"])
        row["versus_original"] = {k: comparison[k] for k in ("changes", "mean", "worst", "worst_grade")}
    return dict(format="jmh-006-v1", variants=keys[1:], models=models,
                replay=jmh_result.merge_replays(results, reference=model.BASE))


def assess(row, scene, replay):
    key = row["id"]
    # The older AP1 differential thresholds remain diagnostic. Matched
    # motion, travel, floor, progression and spill are still mandatory.
    historical = row["probe"]
    failures = list(row["fit"]["reasons"]) + list(scene["failures"])
    failures.extend(f for f in historical["failures"]
                    if f.split()[0] not in historical["checks"])
    if replay["inverse64"][key]["maximum"] >= 2.e-8:
        failures.append("chart float64 inverse")
    if scene["safety"]["float64"]["maximum"] >= 2.e-8 and "native float64 inverse" not in failures:
        failures.append("native float64 inverse")
    return failures


def ranking(data, key):
    # Prefer fewer observed catastrophic errors on actual scene pixels,
    # then the same measure weighted by photographic support on the chart.
    camera = data["models"][key]["scene"]
    chart = data["replay"]["inverse"][key]
    return (camera["safety"]["float32"]["thresholds"]["0.01"],
            chart["thresholds"]["0.01"]["photo_fraction"], -camera["summary"]["min_unique"],
            data["models"][key]["fit"]["mean"], key != model.CONTINUOUS, key)


def decide(data, baseline, variants):
    if (baseline["frames"] != variants["frames"] or baseline["pixels"] != variants["pixels"]
            or set(baseline["models"]) != {model.BASE} or set(variants["models"]) != set(data["variants"])):
        raise ValueError("Different EXR samples or incomplete model coverage")
    data["corpus"] = {k: baseline[k] for k in ("frames", "pixels", "samples")}
    scenes = baseline["models"] | variants["models"]
    for key, row in data["models"].items():
        row["scene"] = scenes[key]
        row["failures"] = assess(row, scenes[key], data["replay"])
    passed = [key for key in data["variants"] if not data["models"][key]["failures"]]
    data["passing"] = sorted(passed, key=lambda k: ranking(data, k))
    data["review"] = data["passing"][:2] if len(passed) != 1 else [passed[0], model.BASE]
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--part", type=Path, action="append")
    for key in ("charts", "original-scenes", "variants", "base"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.part:
        result = combine(args.part)
    else:
        def checked(source, report):
            record = run.read(report)
            if record["decision_sha256"] != sha256(source.read_bytes()).hexdigest():
                raise ValueError("Scenes were evaluated on different settings")
            return record
        result = decide(run.read(args.charts), checked(args.base, args.original_scenes),
                        checked(args.charts, args.variants))
    run.save(args.output_dir, result)
