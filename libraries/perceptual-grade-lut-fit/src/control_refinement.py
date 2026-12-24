"""Matched full fits for the three fixed rational Warp layouts and their reference."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from .control_protection import Design, PARENT, render


STARTS = 64
FULL_FIT = {"solver": "scaled", "max_iterations": 600}
TRANSITIONS = (55., 60., 65.)
BASELINE = Design("current", 60.)
INITIAL = ((BASELINE,),)


if __name__ == "__main__":
    from . import control_convergence, control_refinement, control_toning_search
    control_toning_search.main(control_refinement, run_search=control_convergence.run_search)
