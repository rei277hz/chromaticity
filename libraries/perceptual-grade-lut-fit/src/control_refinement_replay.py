"""Refinement replay with diagnostics restricted to the three fixed transitions."""
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import control_protection_replay as previous, control_protection_select as select
from . import control_refinement as study, control_toning_replay as replay


diagnostics = partial(previous.diagnostics, grid=study.TRANSITIONS)


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=select.PHASES, read_batches=select.batches)
