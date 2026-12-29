"""Measure the matched open grades and replay the frozen controls on an independent chart."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b22_fit, b25_a02, b25_audit, b25_fit, b25_model, b25_replay
from . import b25_saturation_diagnostics as diagnostics, b25_saturation_fit as study
from . import b25_saturation_model as model, linear, xyz


OPEN = tuple((grade, "xyz") for grade in study.GRADES)
VARIANTS = ("a02", "original", *model.PIVOT_VARIANTS)
LABELS = ("A02_1000", "B25 Original (continuous)", "Legacy + Pivot", "Rational · Fixed J_A",
          "Rational · Fixed J_HK")
LGG_VARIANTS = (*VARIANTS[:2], model.LGG)
LGG_LABELS = (*LABELS[:2], "Saturation Lift / Gamma / Gain")
PROFILE_FIELDS = ("recipe", "photo_count", "weights_sha256", "corpus_sha256")


def engine_for(variant):
    return b25_model if variant == "original" else model


def paths(inputs):
    result = [Path(p) for p in inputs]
    if tuple(grade.stem for grade in result) != study.GRADES:
        raise ValueError("Expected both open grades in their declared order")
    return result


def evaluate(args):
    label = LGG_LABELS[-1] if args.variant == model.LGG else LABELS[VARIANTS.index(args.variant)]
    if args.variant == "a02":
        return b25_a02.replay(args, expected=OPEN)
    selection = run.read(args.selection)
    engine = engine_for(args.variant)
    d = study.layout(selection, args.variant)
    inputs, rows = [], []
    for path, mode in args.input:
        grade = Path(path)
        item = run.read(args.fits / (grade.stem + ".json"))
        info = item["inputs"]
        if (item["design"] != d.fields() or item["code"] != d.key or item["mode"] != mode
                or item.get("variant", "original") != args.variant
                or tuple(item["budget"]) != b25_fit.BUDGET or info not in selection["inputs"]
                or info["photo_count"] != 100):
            raise ValueError("Expected the matched fit at the original continuous B25 placement")
        rows.append(b25_replay.replay(d, item["fit"], mode, args.chart, grade, args.profile, info, engine=engine))
        inputs.append(info)
    scene = xyz.load_chart(args.chart).pixels @ linear.XYZ_D65_TO_AP1.T
    audit = b25_audit.audit(d, rows, scene, engine=engine)
    return dict(label=label, variant=args.variant, code=d.key, design=d.fields(),
                inputs=inputs, grades=rows, audit=audit, budget=b25_fit.BUDGET)


def validate(args):
    item = run.read(args.replay)
    if args.variant == "a02":
        return b25_a02.validate(args)
    if item["variant"] != args.variant:
        raise ValueError("Unexpected B25 saturation variant")
    return dict(b25_replay.validate(args, engine=engine_for(args.variant)), variant=args.variant)


def diagnose(args):
    item, validation = run.read(args.replay), run.read(args.validation)
    if (args.variant == "a02" or item["variant"] != args.variant or validation["variant"] != args.variant
            or item["design"] != validation["design"] or item["budget"] != list(b25_fit.BUDGET)):
        raise ValueError("Mismatched replay and independent validation")
    engine = engine_for(args.variant)
    d = engine.Design.read(item["design"])
    result = {}
    for (path, mode), external, row, expected in zip(
            args.input, paths(args.validation_grade), item["grades"], item["inputs"], strict=True):
        grade = Path(path)
        source, _, mass, info = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 256)
        test, _, test_mass, test_info = b22_fit.inputs(args.validation_chart, external, args.profile, mode, "photo", 512)
        if (row["grade"] != grade.stem or row["mode"] != mode or info != expected or info["photo_count"] != 100
                or test_info != validation["grades"][grade.stem]["inputs"]
                or test_info["chart_sha256"] == info["chart_sha256"]
                or any(info[k] != test_info[k] for k in PROFILE_FIELDS)):
            raise ValueError("Diagnostics require the paired 256 and 512 replays")
        unit = row["unit"]
        theta = b25_replay.settings(d, mode, unit, engine=engine)
        result[grade.stem] = dict(
            unit=unit, inputs=info, validation_inputs=test_info,
            saturation_diagnostics=diagnostics.measure(d, theta, unit, mode, source, mass),
            saturation_diagnostics_512=diagnostics.measure(d, theta, unit, mode, test, test_mass),
        )
    return dict(label=item["label"], variant=args.variant, code=item["code"], design=item["design"], grades=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=(*VARIANTS, model.LGG), required=True)
    for key in ("chart", "profile", "output-dir"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--grade", action="append", required=True)
    for key in ("fits", "selection", "replay", "validation", "validation-chart"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--validation-grade", action="append")
    args = p.parse_args()
    args.input = [(grade, mode) for grade, (_, mode) in zip(paths(args.grade), OPEN, strict=True)]
    variants = LGG_VARIANTS if args.variant == model.LGG else VARIANTS
    args.lane, args.lanes = variants.index(args.variant), len(variants)
    run.pin(args.lane, args.lanes)
    if args.validation:
        result = diagnose(args)
    elif args.replay:
        result = validate(args)
    else:
        result = evaluate(args)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
