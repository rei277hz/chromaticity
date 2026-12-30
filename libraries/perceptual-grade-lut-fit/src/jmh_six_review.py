"""Conditional matched Black Level and Toe brackets on the 18 reserve photographs."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(18, 18, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[(9 + early.parse_known_args()[0].lane) % len(lanes)])

from . import alt_order_run as run, jmh_six_model as model, jmh_trio_blind as blind, jmh_trio_scenes as renderer


LABEL = "JMh-Shadows-006"
ORIGINAL = "toe-lift-36"
# Study 005 names the matched broad-shadow edit 'brightness'. It is applied through Toe.
GROUPS = tuple(g for g in blind.GROUPS if g[0] in ("black", "brightness"))


def comparison(decision):
    """Adapt the explicit review decision to the paired renderer, keeping both original fits."""
    ids = decision["review"]
    passed = decision["passing"]
    expected = passed[:2] if len(passed) != 1 else [passed[0], ORIGINAL]
    if ids != expected or ORIGINAL in passed or len(set(passed)) != len(passed):
        raise ValueError("Unexpected Black Level and Toe review pair")
    entries = {}
    for key in ids:
        looks = decision["models"][key]["probe"]["looks"]
        if any((e["control"], e["direction"]) not in GROUPS for look in looks.values() for e in look["edits"]):
            raise ValueError("Unrecognized shadow adjustment")
        # Inclusion is authorized by Study 006. Study 005's chart gate remains
        # available in the private report, including for the original reference.
        entries[key] = dict(design=key, looks=looks, failures=[])
    return dict(models=entries, passing=ids)


def render(args):
    pair = comparison(run.read(args.decision))
    path, checksum, cohort = args.frame
    source = Path(path).name
    rows = []
    if pair["passing"]:
        scene = renderer.load(path, checksum, cohort)
        icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
        rows = renderer.screen(pair, scene, source, args.output_dir, icc, design_for=model.design, large_first=True)
    return dict(source=source, decision_sha256=blind.base.digest(args.decision), cases=rows)


def inventory(decision, digest, replays):
    results = blind.finalize(comparison(decision), digest, replays, label=LABEL, groups=GROUPS)
    results["summary"]["large_only"] = sum(r.get("large_only", False) for r in results["cases"])
    if not decision["review"]:
        results["summary"]["unavailable"] = "No correction qualified for review."
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("render", "finalize", "package", "report"))
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--frame", nargs=3)
    p.add_argument("--replay", type=Path, action="append")
    p.add_argument("--output-dir", type=Path, required=True)
    for name in ("decision", "key", "color", "template", "scores"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "render":
        files = dict(replay=render(args))
    elif args.mode == "finalize":
        files = inventory(run.read(args.decision), blind.base.digest(args.decision), args.replay)
    elif args.mode == "package":
        blind.package(run.read(args.key), args.template, args.replay, out, label=LABEL)
        return
    else:
        rows = blind.resolve(run.read(args.key), run.read(args.scores), label=LABEL)
        files = dict(analysis=blind.report(rows), judgments=rows)
    for name, result in files.items():
        run.save(out, result, name + ".json")


if __name__ == "__main__":
    main()
