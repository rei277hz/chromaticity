"""Replay all eight starts and measure source and mapped spacing for the winners."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_landmark_replay as previous, control_landmark_select as select
from . import control_three_anchor as study, control_toning_replay as replay


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    result = previous.diagnostics(theta, design, scene, mode, residual, weights, halves)
    spacing(result["curves"]["landmarks"], design.key)
    return result


def spacing(landmarks, key):
    source = np.asarray(landmarks["input_nits"][:-2])
    if not np.all(np.diff(source) > 0.):
        raise ValueError(f"Unordered source nits in {key}")
    landmarks.update(source_gap_ev=np.diff(np.log2(source)).tolist(),
                     mapped_gap_j=np.diff(landmarks["actual_j"][:-2]).tolist())


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=study.PHASES, read_batches=select.batches)
