"""Deterministic public PG 0.1.2 probes generated without any fitted grade or chart."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np

from . import pg012_reference as ref, pg012_spec as spec, ap1_guard, pg012_model as model, linear


def polar(j, radius, degrees):
    """Make linear XYZ probes at named positions of the signed JMh chart."""
    j, radius, angle = np.broadcast_arrays(j, radius, np.deg2rad(degrees))
    points = np.stack((j, radius * np.cos(angle), radius * np.sin(angle)), axis=-1).reshape(-1, 3)
    return np.asarray(model.leave(points)) @ linear.AP1_TO_XYZ_D65.T


def mixed():
    """A reproducible synthetic grade with a separate edit on every open control."""
    controls = dict(exposure=.25, source_x=.318, source_y=.335, cr_balance=.08, yb_balance=-.11,
                    cr_spread=4., yb_spread=-8., cr_heading=4., yb_heading=-6.,
                    toe_lift_ev=.5, input_midtones_ev=-.25, input_highlights_ev=.25,
                    midtone_contrast=.7, white_contrast=-1.25,
                    merged_black_level=.5, toning_shadows_a=.25, toning_shadows_b=-.4,
                    toning_low_midtones_a=1., toning_low_midtones_b=.7,
                    toning_midtones_a=-1.3, toning_midtones_b=1.5,
                    toning_white_a=1.7, toning_white_b=-1.,
                    toning_highlights_a=.55, toning_highlights_b=-.3,
                    saturation_contrast=1.15, saturation_stops=-.15,
                    shadow_saturation=.3, highlight_saturation=-.2, warp_neutral_protection=.33)
    hues = spec.HUES
    for i, hue in enumerate(hues):
        pair = hue + "_" + hues[(i + 1) % len(hues)]
        k = (i - 2.5) / 2.5
        controls["warp_exposure_stops_" + hue] = .3 * k
        controls["warp_radial_density_" + hue] = -24. * k
        controls["warp_radial_hue_offset_" + hue] = 9. * k
        controls["warp_midpoint_density_" + pair] = .2 * k
        controls["warp_midpoint_hue_" + pair] = -18. * k
    return controls


OUTPUT = dict(compression_strength=.72, compression_knee=.55, compression_density=.35)


def cases(ref=ref, spec=spec, output=OUTPUT):
    samples = np.array([[.25, .18, .04], [.15, .07, .42], [.5, .8, .2], [3., 1., .8],
                        [-.09, -.07, -.04], [-.16, .23, .63], [0., 0., 0.],
                        [1.e-6, 2.e-6, 5.e-6], [15., 24., 51.]])
    angles = (np.arange(0., 360., 30.)[:, None] + [-.02, 0., .02]).ravel()
    seams = polar(48., 20., angles)
    levels = np.array([0., 2., 12., 49., 79.99, 80., 80.01, 120., 300.])
    knots = np.array([*spec.TONE_J, *spec.TONING_J])
    neutrals = polar(np.r_[knots, -knots], 0., 0.)
    edits = mixed()
    warp = {k: v for k, v in edits.items() if k.startswith("warp_")}
    results = []

    def add(name, pixels, controls, *, inverse=False, gamut=None):
        settings = spec.DEFAULTS | controls
        expected = ref.evaluate_xyz(pixels, settings, gamut=gamut, inverse=inverse)
        results.append(dict(name=name, controls=settings, gamut=gamut, inverse=inverse,
                            xyz=pixels.tolist(), expected_xyz=expected.tolist()))
        return expected

    add("reset", samples, {})
    forward = add("mixed", samples, edits)
    add("inverse", forward, edits, inverse=True)
    add("linear", samples, dict(exposure=.5, source_x=.8, source_y=.7, cr_heading=-32.))
    add("hue_seams", seams, warp)
    add("tone", neutrals, dict(toe_lift_ev=1., input_midtones_ev=-1.,
                              input_highlights_ev=1., midtone_contrast=2., white_contrast=-1.5))
    add("black", neutrals, dict(merged_black_level=3.))
    add("toning", polar(np.r_[knots, -knots], 17., 58.),
        {k: v for k, v in edits.items() if k.startswith("toning_")})
    add("saturation", samples, dict(saturation_contrast=1.2, saturation_stops=-.25))
    add("regional_saturation", polar(np.r_[levels, -levels], 33., 32.),
        dict(shadow_saturation=-.65, highlight_saturation=.45))
    add("exposure", seams, {k: v for k, v in warp.items() if "exposure" in k or "neutral" in k})
    for gamut in ap1_guard.GAMUTS:
        add("output_" + gamut, samples, edits | output, gamut=gamut)
    return results


def main(ref=ref, spec=spec, output=OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    data = dict(model=ref.CODE, xyz_relative_limit=ref.XYZ_RELATIVE_LIMIT,
                xyz_absolute_floor=ref.XYZ_ABSOLUTE_FLOOR, cases=cases(ref, spec, output))
    (args.output_dir / "fixtures.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
