"""Full-budget matched B01 grade fits on the training half of the 256 chart."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b01_loss, b01_model, f9_fit, f9_model, warp_fit, xyz


def design_for(selection):
    if selection is None:
        return b01_model.FIXED_CODE, b01_model.FIXED
    entry, = selection["next"]
    design = f9_model.Design.read(entry["design"])
    if (entry["code"] != b01_model.CONTINUOUS_CODE or design.ties
            or list(design.locations) != selection["winner"]["locations"]):
        raise ValueError("Expected the frozen B01 continuous placement")
    return entry["code"], design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection"):
        parser.add_argument("--" + key, type=Path, required=key != "selection")
    parser.add_argument("--input", nargs=3, required=True)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.slot, args.lanes)
    source = xyz.load_chart(args.chart)
    if source.size != 256:
        raise ValueError("The B01 fits require the 256 training chart")
    path, mode, profile = args.input
    grade = Path(path)
    code, design = design_for(run.read(args.selection) if args.selection else None)
    data = run.inputs(source, grade, mode, Path(profile))[-1]
    starts, limit = f9_fit.BUDGET["final"]
    winners = warp_fit.fit(design, data, mode, workers, starts, limit,
                           model=b01_model.backend(design), kernels=b01_loss)
    record = dict(grade=grade.stem, mode=mode, code=code, design=design.fields(), chart=source.digest,
                  starts=starts, limit=limit, winners=winners)
    run.save(args.output_dir, record, grade.stem + ".json")


if __name__ == "__main__":
    main()
