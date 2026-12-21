"""Screen each fitted circular Warp and measure it on a common input-hue axis."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance_replay as previous, control_hue as study, control_hue_select as select
from . import control_toning_replay as replay, control_warp_tone as geometry, full, warp


HUE_STEP = 15
HUE_BINS = tuple(f"Hue {h}–{h + HUE_STEP}°" for h in range(0, 360, HUE_STEP))
RAMP = np.linspace(0., 360., 361)


@jax.jit
def _map(controls, angles, hue):
    """Unwrap against the first destination so even a narrow sector crossing 0° is measured exactly."""
    anchors = controls[:-1].reshape(6, 5)
    i, t = warp.sector_fraction(hue, angles)
    j = (i + 1) % 6
    offset, gain = geometry.interpolate(anchors, i, j, t, "midpoint", angles=angles)
    widths = jnp.diff(jnp.append(angles, angles[0] + 360.))
    gaps = jnp.mod(widths + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
    left = angles[0] + anchors[0, 2] + jnp.cumsum(jnp.r_[0., gaps[:-1]])
    output = left[i] + offset - anchors[i, 2] + widths[i] * t
    output += 360. * jnp.floor((hue - angles[0]) / 360.)
    exposure = anchors[i, 0] + t * (anchors[j, 0] - anchors[i, 0])
    return output, gain, exposure


def inspect(controls, d):
    knots = np.r_[d.angles, d.midpoints]
    probes = np.unique(np.r_[np.linspace(0., 360., 7201), knots])
    angles = jnp.asarray(d.angles, dtype=float)
    output, gain, exposure = map(np.asarray, _map(controls, angles, probes))
    # Two probes closer than rounding precision can coincide in output even
    # on a valid near-flat arc. Use the regular mesh for the derivative test.
    index = np.searchsorted(probes, np.linspace(0., 360., 7201))
    derivative = np.diff(output[index]) / np.diff(probes[index])
    turn = float(output[-1] - output[0])
    actual = output[np.searchsorted(probes, d.angles)]
    delta = (actual - d.angles - controls[2:-1:5] + 180.) % 360. - 180.
    passed = bool(np.isfinite([output, gain, exposure]).all() and np.all(gain > 0.) and np.all(derivative > 0.)
                  and abs(turn - 360.) < 1.e-8 and np.max(np.abs(delta)) < 1.e-8)
    if not np.isfinite([output, gain, exposure]).all():
        raise FloatingPointError(f"Nonfinite hue mapping for {d.key}")
    ramp = np.searchsorted(probes, RAMP)
    # A whole turn has no effect on the edit. Center the display on its
    # median rotation so neighboring outputs never jump between ±180°.
    shift = output[ramp] - RAMP
    shift -= 360. * np.rint(np.median(shift) / 360.)
    return ({"tested": len(probes), "turn": turn, "min_rate": float(derivative.min()),
             "max_rate": float(derivative.max()), "passed": passed},
            {"shift": shift.tolist(), "gain": gain[ramp].tolist(), "exposure": exposure[ramp].tolist(),
             "destinations": (actual % 360.).tolist(),
             "midpoints": (output[np.searchsorted(probes, d.midpoints)] % 360.).tolist()})


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    measured = previous.measure(theta, study.RESPONSE, scene, residual, weights, halves,
                                angles=jnp.asarray(design.angles, dtype=float), widths=design.sector_widths)
    screen, curves = inspect(theta[full.WARP], design)
    measured["warp_screen"]["hue"] = screen
    measured["warp_screen"]["passed"] &= screen["passed"]
    return dict(measured, hue=curves, overlap={})


if __name__ == "__main__":
    replay.main(model=study, measure=diagnostics, phases=select.PHASES, read_batches=select.batches, hue_step=HUE_STEP)
