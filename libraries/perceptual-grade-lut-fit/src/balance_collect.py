"""Merge complete matched replays. Only the 256 chart can select a later fit."""
import argparse
from dataclasses import replace
from pathlib import Path

from . import alt_order_run as run, balance_integrated, balance_model as exact, balance_report as report


def design(fields):
    # The table and implementation are deployment choices for an already fitted design.
    fit = {k: v for k, v in fields.items() if k not in ("implementation", "fit_key", "table")}
    if fit.get("tone_family") == "integrated":
        return balance_integrated.Design.read(fit)
    fit.pop("tone_family", None)
    return exact.Design.read(fit)


def variants(result):
    return result["variants"] if "variants" in result else [result]


def merge(rows, prior=None):
    """Match chart identities, solver budgets and validation grade fingerprints."""
    if not rows and not prior:
        raise ValueError("No complete model comparisons")
    previous = prior or {}
    meta = ("chart", "validation_chart", "starts", "max_iterations")
    header = {k: (prior or rows[0]).get(k) for k in meta}
    output = {key: previous.get(key, {}).copy() for key in ("designs", "targets", "costs", "placement")}
    # Multiple combinations may reuse a previous parent's records.
    for name, old in list(output["targets"].items()):
        output["targets"][name] = dict(old, orders=old["orders"].copy())
    for row in rows:
        code = row["code"]
        fields = row["design"]
        fit_key = fields.get("fit_key", code)
        if code in output["designs"] or any(row.get(k) != header[k] for k in meta):
            raise ValueError("Duplicate design or mismatched replay budget or chart")
        if code != report.HISTORICAL and design(fields).key != fit_key:
            raise ValueError("Unexpected design key")
        if (row["placement"]["locations"] != fields["locations"] or
                output["placement"].get(fit_key, row["placement"]) != row["placement"]):
            raise ValueError("Model or table placement drift")
        output["designs"][code] = fields
        output["costs"][code] = row["costs"]
        output["placement"][fit_key] = row["placement"]
        if output["targets"] and row["targets"].keys() != output["targets"].keys():
            raise ValueError("Inconsistent grade inventory")
        for name, entry in row["targets"].items():
            metadata = {k: v for k, v in entry.items() if k != "values"}
            target = output["targets"].setdefault(name, dict(metadata, orders={}))
            if metadata != {k: v for k, v in target.items() if k != "orders"}:
                raise ValueError("Inconsistent grade metadata")
            target["orders"][code] = entry["values"]
    return {**output, **header}


def selection(data, phase):
    picks = [design(data["designs"][k]) for k in data["next"]]
    result = {"next": [], "placement": {}, "parents": [d.fields() for d in picks]}
    if phase == "orders":
        result["next"] = [replace(parent, edits=edits).fields() for parent in picks for edits in exact.REDUCTIONS]
    elif phase == "finalists":
        result["next"] = [d.fields() for d in picks]
        result["placement"] = {d.key: data["placement"][d.key] for d in picks}
    return result


def collect(phase, family, results, prior=None):
    histories = []
    rows = []
    for result in results:
        if "combinations" in result:
            histories.append(result["history"])
            for item in result["combinations"]:
                rows.extend(variants(item))
        else:
            rows.extend(variants(result))
    data = merge(rows, prior)
    refined = phase == "study"
    families = ("exact", "integrated") if refined else (family,)
    count = {"orders": 4, "singles": 0, "finalists": 12, "study": 0}[phase]
    if (data["starts"], data["max_iterations"]) != ((32, 750) if refined else (8, 250)):
        raise ValueError("Unexpected comparison budget")
    if refined and (report.HISTORICAL not in data["designs"] or len(data["placement"]) != 25
                    or len(data["designs"]) != 37):
        raise ValueError("Expected 24 finalists, 36 implementations and one historical comparison")
    data.update(report.summarize(data["targets"], data["designs"], data["costs"], refined,
                                 families=families, next_count=count))
    data.update(phase=phase, families=list(families), combinations=histories)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("orders", "singles", "finalists", "study"), required=True)
    parser.add_argument("--family", choices=("exact", "integrated"))
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prior = run.read(args.prior) if args.prior else None
    data = collect(args.phase, args.family, [run.read(p) for p in args.result], prior)
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, selection(data, args.phase), "selection.json")
    (args.output_dir / "summary.md").write_text(report.markdown(data))


if __name__ == "__main__":
    main()
