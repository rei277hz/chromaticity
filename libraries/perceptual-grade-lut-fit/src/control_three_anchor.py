"""Eight matched starts for three sub-white anchors and their two-anchor references."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_compact, control_model
from .control_landmarks import BASELINE, Design, PARENT, decode, neutral, predict, render


STARTS = control_model.STARTS
PREVIOUS_ROWS = tuple(control_compact._START_ROWS)
HALF = tuple(map(float, neutral(203. * np.exp2([-7.5, -2.5]))))
REVISED = Design(layout="shared", rounded=True, tone_pair=HALF, toning_pair=HALF)
BENDS = Design(intervals=(0, 3))
INITIAL = ((BASELINE,), (REVISED,), (BENDS,))
PHASES = ("capacity", "anchors")


if __name__ == "__main__":
    from . import control_three_anchor, control_toning_search
    control_toning_search.main(control_three_anchor)
