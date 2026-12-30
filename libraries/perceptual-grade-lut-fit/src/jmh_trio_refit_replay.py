"""Score every confirmed JMh trio fit once on the independent 512 chart."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(6, 6, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane % len(lanes)])

from . import alt_order_run as run, jmh_probes, jmh_result, jmh_shadow_replay, jmh_trio_model as models
from . import jmh_shadow_decision, jmh_trio_refit_merge


def replay(args):
    state = run.read(args.decision)
    digest = sha256(args.decision.read_bytes()).hexdigest()
    keys = list(state["models"])
    if (state["format"] != jmh_trio_refit_merge.FORMAT or state["budget"] != "full" or len(keys) > 3
            or (keys and keys[0] != "current")):
        raise ValueError("Expected a complete frozen confirmation")
    if args.slot is not None:
        if not 0 <= args.slot < len(keys):
            return dict(unused=True, slot=args.slot, decision=digest)
        key = keys[args.slot]
        d = models.design(key)
        fitted = dict(state["models"][key], landmarks=jmh_shadow_decision.landmarks(d))
        item = jmh_shadow_replay.replay_design(args, fitted, state, digest, d)
        item["model"]["geometry"] = {
            row["grade"]: jmh_probes._geometry(models.curve(d, row["controls"]))[0]
            for row in item["model"]["fits"]
        }
        return item

    records = {}
    for i, path in enumerate(args.replay):
        item = run.read(path)
        if item["decision"] != digest:
            raise ValueError("Mismatched frozen decision")
        if i >= len(keys):
            if not item["unused"] or item["slot"] != i:
                raise ValueError("Unexpected replay")
            continue
        key = keys[i]
        source, replayed = state["models"][key], item["model"]
        if (item["id"] != key or replayed["id"] != key or item["inputs"] != records.get("current", item)["inputs"]
                or any((a["grade"], a["controls"], a["losses"]["holdout"]) !=
                       (b["grade"], b["controls"], b["losses"]["holdout"])
                       for a, b in zip(source["fits"], replayed["fits"], strict=True))):
            raise ValueError("Changed fit or validation data")
        records[key] = item
    if list(records) != keys:
        raise ValueError("Missing validation fit")
    return dict(state, decision_sha256=digest, models={k: v["model"] for k, v in records.items()},
                replay=jmh_result.merge_replays(records, reference="current") if records else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "validation", "profile", "decision"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "decision"))
    for key in ("slot", "lane"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--grades", nargs=2, action="append", type=Path)
    parser.add_argument("--replay", action="append", type=Path)
    arguments = parser.parse_args()
    run.save(arguments.output_dir, replay(arguments))
