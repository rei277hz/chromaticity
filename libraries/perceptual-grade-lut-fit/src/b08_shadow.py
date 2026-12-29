"""Post-selection diagnostic for the high-error photographic exposure pair."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_replay, b03_feasibility, b06_search, b08_layout
from . import b08_model as model, b08_screen, chart_fit, linear, tone, warp_fit, xyz


GRADE = "evm2-rgc-8547-evp2-rgc-2383fix"
CHALLENGER = "B08-plateau-CF-QO-b4-r2.5-00"


def variant(reference, challenger, index):
    # A two-by-two comparison of the Shadows destination and all remaining constants.
    base = (reference, challenger)[index // 2]
    anchor = (reference, challenger)[index % 2]
    return replace(base, locations=(anchor.locations[0], *base.locations[1:]))


def initial(design, mode, previous):
    original = b06_search.starts_for([design], mode, starts=2)
    # A higher first input, preserving the original Midtones setting, and a
    # complete warm start. Neither may replace the frozen comparison.
    z = original[0][2]
    one_nit = np.log(1. / tone.LOWER[0]) / np.log(tone.UPPER[0] / tone.LOWER[0])
    return [*original, (design, 2, model.edit(design, z, 9, one_nit)),
            (design, 3, design.transport(previous, mode))]


def diagnose(args):
    workers = run.pin(args.index, 32)
    source = xyz.load_chart(args.chart)
    archive, selection = run.read(args.archive), run.read(args.selection)
    reference = b08_screen.reference(archive, source.digest)
    challenger, = [model.Design.read(r["design"]) for r in selection["next"] if r["code"] == CHALLENGER]
    if selection["chart"] != source.digest or challenger.key != CHALLENGER:
        raise ValueError("Mismatched B08 shadow probe")
    design = variant(reference, challenger, args.index)
    (path, mode, profile), = [row for row in args.input if Path(row[0]).stem == GRADE]
    pixels, _, keep, weights, train = run.inputs(source, Path(path), mode, Path(profile))
    previous = archive["targets"][GRADE]["orders"][b08_screen.PARENT]["photo"]["unit"]
    jobs = initial(design, mode, previous)
    backend = model.backend(design)
    fits = warp_fit.fit(design, {"photo": train["photo"]}, mode, workers, len(jobs), 60, model=backend,
                        keep_starts=True, make_jobs=lambda *a, **k: jobs)
    b03_feasibility.freeze(design, model, mode, train["uniform"][0], fits)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    target = chart_fit.target_coordinates(pixels[keep], mode)
    starts, score = b02_replay._scorer(design, backend, mode, fits["photo"], scene, target, keep,
                                       weights["photo"][keep], ~source.holdout[keep])
    rows = {}
    for i, label in enumerate(("local_0", "local_1", "one_nit", "transfer")):
        z = np.asarray(starts[i]["best_unit"])
        theta = model.decode(z, design.mask(mode), design)
        rows[label] = dict(**score(i), feasible=starts[i]["feasibility"]["passed"],
                           initial_nits=float(model.decode(jobs[i][2], design.mask(mode), design)[9]),
                           nits=float(theta[9]), contrast=float(theta[design.shadow_indices[0]]))
    return dict(grade=GRADE, chart=source.digest, base=design.key, design=design.fields(),
                headroom=float(b08_layout.headroom(design.locations[0])), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "selection", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, diagnose(args))


if __name__ == "__main__":
    main()
