"""Publish matched shadow measurements and scene previews after the holdout decision."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from shutil import copytree

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

from . import alt_order_run as run, jmh_result, jmh_shadow_decision as decision
from . import jmh_shadow_report as viewer, jmh_trial as trial


def finalize(args):
    state = run.read(args.decision)
    models = state["models"]
    digest = sha256(args.decision.read_bytes()).hexdigest()
    if (state["format"] != trial.FORMAT or [m["id"] for m in models] != ["current", *state["next"]]
            or any(state[k] != v for k, v in decision.decide(models).items())):
        raise ValueError("Changed shadow decision")
    scenes = run.read(args.scenes / "scenes.json")
    if (scenes["format"] != "jmh-shadow-scenes-v1" or scenes["decision_sha256"] != digest
            or len(scenes["frames"]) != 18):
        raise ValueError("Mismatched reserve frames")
    records = {}
    for model, path in zip(models, args.replay, strict=True):
        item = run.read(path)
        key = model["id"]
        measured = item["model"]
        if (item["decision"] != digest or item["id"] != key or measured["id"] != key
                or item["inputs"] != records.get("current", item)["inputs"]
                or any(measured[k] != v for k, v in model.items() if k != "fits")):
            raise ValueError("Mismatched model or photographic inputs")
        for old, new in zip(model["fits"], measured["fits"], strict=True):
            if (any(old[k] != new[k] for k in old if k not in ("losses", "inverse", "inverse_error"))
                    or any(new["losses"][s] != v for s, v in old["losses"].items())
                    or new["inverse"][:1] != old["inverse"]):
                raise ValueError(f"Changed fit for {key} / {old['grade']}")
        records[key] = item
    report = dict(state, inputs=records["current"]["inputs"], decision_sha256=digest, ablation=run.read(args.ablation),
                  models=[r["model"] for r in records.values()], scenes=scenes,
                  replay=jmh_result.merge_replays(records, reference="current"))
    viewer.write(args.output_dir, report)
    run.save(args.output_dir, report, "report.json")
    copytree(args.scenes / "scenes", args.output_dir / "scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "decision", "scenes", "ablation"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--replay", type=Path, action="append", required=True)
    finalize(parser.parse_args())
