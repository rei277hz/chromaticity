"""Complete interrupted runs of failing half stops after the first adjacent retries."""
import argparse
import json
from pathlib import Path

from . import pg012_chart_sweep as sweep


def pending(initial, repeated):
    if "rows" not in initial and initial["final"] is None:
        return repeated
    rows = repeated["rows"]
    if [r["positions"] for r in rows] != [r["positions"] for r in initial["rows"]]:
        raise ValueError("Repeat changed the Toning Shadows grid")
    # When the upper end of a failed run recovers, its immediate predecessor
    # may now be isolated. Cover every remaining failure below the last pass
    # once, so no new isolated point can be left untested after this batch.
    passed = [sweep.passed(r["change"]) for r in rows]
    last = max(i for i, ok in enumerate(passed) if ok)
    todo = [i for i in range(1, last) if not passed[i] and i not in initial["isolated"]]
    return dict(repeated, isolated=todo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "repeated", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = pending(json.loads(args.initial.read_text()), json.loads(args.repeated.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")
