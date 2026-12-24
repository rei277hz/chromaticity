"""Independent matched fits for the F9-044 screen and frozen layouts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, f9_model as model, warp_fit, xyz


BUDGET = {"screen": (8, 250), "short": (32, 750), "final": (64, 1500)}
FLOORS = (.1, .025, .05, .2)
ARITHMETIC = ((.5, 1., 1.5, 2.), (1., 2., 3., 4.), (.25, .5, 1., 2., 4.))


def experiments():
    """Every isolated change has a matching 8-start reference."""
    choices = []
    for black in model.BLACKS:
        for floor in FLOORS:
            choices.append((f"Black {black} × {floor:g}", model.Design(black=black, floor=floor)))
    for i, family in enumerate(("Toning power", "Tangent power", "Shadow shape")):
        for value in ARITHMETIC[i]:
            if value != model.SHAPES[i]:
                shapes = list(model.SHAPES)
                shapes[i] = value
                choices.append((f"{family} {value:g}", model.Design(shapes=tuple(shapes))))
    choices.extend(("Range " + name, model.Design(ranges=(name,))) for name in model.RANGES)
    return choices


def design_for(phase, index, selection):
    if phase == "screen":
        return experiments()[index][1]
    if phase == "final" and index == 0 and selection is None:
        return model.BASELINE
    designs = run.read(selection)["next"]
    return model.Design.read(designs[index]["design"]) if index < len(designs) else None


def fit(design, source, inputs, phase, workers):
    modes = {m for _, m, _ in inputs}
    mode, = modes
    data = {}
    for grade, _, profile in inputs:
        train = run.inputs(source, grade, mode, profile)[-1]
        for k in run.OBJECTIVES:
            data[grade.stem, k] = train[k]
    starts, limit = BUDGET[phase]
    winners = warp_fit.fit(design, data, mode, workers, starts, limit, model=model.backend(design))
    return {grade.stem: dict(grade=grade.stem, mode=mode, design=design.fields(), chart=source.digest,
                             starts=starts, limit=limit,
                             winners={k: winners[grade.stem, k] for k in run.OBJECTIVES})
            for grade, _, _ in inputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "previous"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--phase", choices=BUDGET, required=True)
    for key in ("index", "slot", "lanes"):
        parser.add_argument("--" + key, type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.slot, args.lanes)
    design = design_for(args.phase, args.index, args.selection)
    inputs = [(Path(g), mode, Path(p)) for g, mode, p in args.input]
    if design is None:
        result = {grade.stem: None for grade, _, _ in inputs}
    else:
        result = fit(design, xyz.load_chart(args.chart), inputs, args.phase, workers)
    for grade, value in result.items():
        run.save(args.output_dir, value, grade + ".json")
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
