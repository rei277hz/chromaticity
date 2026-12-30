"""Export the original two-control settings before testing any numerical changes."""
import argparse
import json
from pathlib import Path


def freeze(decision, short):
    key = "toe-lift-36"
    item = decision["models"][key]
    if len(item["fits"]) != 9 or item["failures"] != ["validation minimum independence"]:
        raise ValueError("Unexpected Study 005 reference")
    fits = [{k: row[k] for k in ("grade", "mode", "controls", "losses", "hits", "steps")}
            for row in item["fits"]]
    for row in fits:
        row["losses"] = {k: row["losses"][k] for k in ("train", "holdout", "uniform_holdout")}
    reference = {}
    for label, data in (("short", short), ("full", decision)):
        old = data["models"]["current"]
        reference[label] = dict(pressure=old["fit"]["pressure"], fits=[
            dict(grade=r["grade"], losses=dict(holdout=r["losses"]["holdout"])) for r in old["fits"]])
    replay = decision["replay"]
    grades = {name: dict(inverse={key: row["inverse"][key]}) for name, row in replay["grades"].items()}
    return dict(format="jmh-toe-005-frozen-v1", models={key: dict(id=key, fits=fits, layout=item["layout"],
                fit=item["fit"], name=item["name"])}, reference=reference,
                replay=dict(grades=grades, inverse={key: replay["inverse"][key]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("decision", "short", "output-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    result = freeze(json.loads(a.decision.read_bytes()), json.loads(a.short.read_bytes()))
    a.output_dir.mkdir(exist_ok=True, parents=True)
    (a.output_dir / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
