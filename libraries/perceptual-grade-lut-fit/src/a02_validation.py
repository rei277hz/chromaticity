"""Apply the study's numerical screens to the single 1,000-nit A02 design."""
import argparse
from functools import partial
from math import isclose
from pathlib import Path
from statistics import fmean

from . import alt_order_report, alt_order_run as run, f9_checks, f9_collect, f9_fit, f9_model, f9_replay, warp_report, xyz
from .a02_highlights import A02_1000, CODE, HIGHLIGHTS_NITS, ROUNDTRIP_TOLERANCE
from .a02_model import A02


STAGES = ("open_roundtrip", "hue_density", "tone", "black", "toning", "saturation", "compression", "exposure")
CHARTS = ("holdout", "validation")


def _fits(targets, code=CODE):
    for grade, row in targets.items():
        pair = row["orders"][code]
        if pair.keys() != set(run.OBJECTIVES):
            raise ValueError(f"Missing training objective for {grade}")
        expected = set(STAGES)
        if row["mode"] == "aces":
            expected.add("output")
        for weight, fit in pair.items():
            screens = fit["screens"]
            if screens.keys() != expected or len(fit["starts"]) != f9_fit.BUDGET["final"][0]:
                raise ValueError(f"Incomplete final replay for {grade} / {weight}")
            yield grade, weight, fit


def _stages(fits):
    for name in (*STAGES, "output"):
        checks = [fit["screens"][name] for _, _, fit in fits if name in fit["screens"]]
        tolerance, = {check["tolerance"] for check in checks}
        errors = [check["max_error"] for check in checks]
        yield name, dict(passed=all(check["passed"] for check in checks),
                         tested=sum(check["tested"] for check in checks),
                         failures=sum(check["failures"] for check in checks),
                         max_error=None if None in errors else max(errors), tolerance=tolerance)


def _replay_archive(args, targets, code, design, chart, validation, *, recheck=True):
    # Replay the saved winning coordinates on today's inputs. Never carry
    # old screen results across a change in the numerical tolerances.
    source = xyz.load_chart(args.chart)
    entries, units = {}, []
    for name, (mode, target, keep, weights) in f9_replay._grades(args, source).items():
        pair = targets[name]["orders"][code]
        entries[name] = dict(mode=mode, winners=pair), target, keep, weights
        units.extend(pair[w]["unit"] for w in run.OBJECTIVES)
    screens = partial(f9_checks.screen, tolerance=ROUNDTRIP_TOLERANCE) if recheck else lambda *_: {}
    replay = alt_order_report.replay(args, source, design, {}, units, entries, screens=screens,
                                     backend=f9_model.backend(design), physical=f9_model.physical)
    if chart != replay["chart"] or validation != replay["validation_chart"]:
        raise ValueError(f"{code} chart changed since fitting")
    for name, row in replay["targets"].items():
        if any(row[k] != targets[name][k] for k in ("mode", "validation_sha256", "validation_retained")):
            raise ValueError(f"{code} validation input changed for {name}")
        for w, fit in row["values"].items():
            original = targets[name]["orders"][code][w]
            for part in CHARTS:
                if not isclose(fit[part][w]["loss"], original[part][w]["loss"], rel_tol=1.e-8, abs_tol=1.e-10):
                    raise ValueError(f"{code} replay mismatch for {name} / {w} / {part}")
            if recheck:
                original.update(screens=fit["screens"], passed=fit["passed"])


def _compare(targets, chart, validation, historical):
    """Match the archived +2.5 EV runs without making them part of the gate."""
    if (historical["chart"] != chart or historical["validation_chart"] != validation
            or historical["designs"]["A02"] != A02.fields()
            or tuple(historical["budgets"]["final"]) != f9_fit.BUDGET["final"]
            or historical["targets"].keys() != targets.keys()):
        raise ValueError("Expected the matching historical A02 study")
    paired = {}
    for name, row in targets.items():
        ref = historical["targets"][name]
        original = ref["orders"]["A02"]
        if (any(ref[k] != row[k] for k in ("mode", "validation_sha256", "validation_retained"))
                or any(original[w]["screens"]["open_roundtrip"]["chart"] !=
                       row["orders"][CODE][w]["screens"]["open_roundtrip"]["chart"] for w in run.OBJECTIVES)):
            raise ValueError(f"Mismatched historical chart coverage for {name}")
        paired[name] = dict(row, orders={**row["orders"], "A02": original})
    result = {}
    for part in CHARTS:
        scores = warp_report._scores(paired, CODE, "A02", part)
        scores["reference_delta_e_squared"] = fmean(
            row["orders"]["A02"][w][part][w]["loss"] for row in paired.values() for w in run.OBJECTIVES)
        result[part] = scores
    return result


def summarize(folder, historical=None, *, frozen=None):
    entry = dict(code=CODE, design=A02_1000.fields())
    targets, costs, chart, validation = f9_collect.collect({"next": [entry]}, folder, "final")
    if frozen is not None:
        _replay_archive(frozen, targets, CODE, A02_1000, chart, validation)
    fits = list(_fits(targets))
    failures = warp_report._failures(targets, CODE)
    quality = {part: fmean(fit[part][w]["loss"] for _, w, fit in fits) for part in CHARTS}
    return dict(**entry, highlights_nits=HIGHLIGHTS_NITS, chart=chart, validation_chart=validation,
                budget=f9_fit.BUDGET["final"], targets=targets, costs=costs[CODE],
                passed=not failures, failures=failures, stages=dict(_stages(fits)),
                mean_delta_e_squared=quality,
                comparison=_compare(targets, chart, validation, historical) if historical is not None else None)


def _error(value):
    return "nonfinite" if value is None else f"{value:.6g}"


def markdown(data):
    verdict = "Pass" if data["passed"] else "Fail"
    starts, steps = data["budget"]
    lines = [
        "# A02 with 1,000-nit Shared Highlights", "",
        f"**Numerical soundness — {verdict}.** Nine grades, two training objectives, "
        f"{starts} starts per fit and up to {steps:,} iterations per start.", "",
        "FP64 checks cover all retained 256 chart pixels. Individual stages also receive stress probes. "
        "The display limiter is tested forward only. The 512 chart measures quality with frozen settings.", "",
        "| Screen | Tested | Failed rows | Max error | Tolerance | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, check in data["stages"].items():
        lines.append(f'| {name} | {check["tested"]:,} | {check["failures"]:,} | {_error(check["max_error"])} '
                     f'| {check["tolerance"]:g} | {"Pass" if check["passed"] else "Fail"} |')
    for failure in data["failures"]:
        g, w = failure["grade"], failure["training"]
        for name in failure["stages"]:
            check = data["targets"][g]["orders"][CODE][w]["screens"][name]
            reason = (f'{check["worst_source"]} {check["worst_index"]}, input {check["worst_input"]}'
                      if "worst_input" in check else "failed stage invariant, see report.json")
            lines.extend(["", f'**{g} / {w} / {name}** — {check["failures"]} failed rows, '
                          f'maximum {_error(check["max_error"])}, tolerance {check["tolerance"]:g}, {reason}.'])
    lines.extend(["", "## Fit quality", "",
                  "Mean modCAM16 UCS ΔE² across the 18 fits, each scored with its training weights. "
                  "Relative changes average the individual percentages against historical +2.5 EV A02.", "",
                  "| Chart | 1,000 nits | +2.5 EV | Mean change | Worst change |",
                  "|---|---:|---:|---:|---:|"])
    for part, title in zip(CHARTS, ("256 holdout", "512 validation"), strict=True):
        values = "— | — | —"
        if data["comparison"]:
            scores = data["comparison"][part]
            values = (f'{scores["reference_delta_e_squared"]:.5f} | {scores["joint_change_pct"]:+.3f}% | '
                      f'{scores["worst_diagonal_grade_pct"]:+.3f}%')
        lines.append(f'| {title} | {data["mean_delta_e_squared"][part]:.5f} | {values} |')
    lines.extend(["", "| Grade | Weights | 256 ΔE² | 512 ΔE² | Numerical checks |", "|---|---|---:|---:|---|"])
    for g, w, fit in _fits(data["targets"]):
        lines.append(f'| {g} | {w} | {fit["holdout"][w]["loss"]:.5f} | {fit["validation"][w]["loss"]:.5f} '
                     f'| {"Pass" if fit["passed"] else "Fail"} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--input", nargs=3, action="append")
    for name in ("chart", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    historical = run.read(args.historical) if args.historical else None
    if args.frozen or historical is not None:
        run.pin(0, 16)
    result = summarize(args.scores, historical, frozen=args if args.frozen else None)
    if historical is not None:
        _replay_archive(args, historical["targets"], "A02", A02, result["chart"], result["validation_chart"],
                        recheck=False)
    run.save(args.output_dir, result, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(result))


if __name__ == "__main__":
    main()
