"""Reproduce the B09 knee/transition collision in the compiled compression stage."""
from dataclasses import replace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_model, b09_model as model, balance_checks, control_appearance as app, stages, warp_checks,
)
from color_tools.perceptual_grade_lut_fit.a02_highlights import ROUNDTRIP_TOLERANCE


# Fitted compression coordinates and chart sizes from the three rejected short
# starts. The stage also depends on the fitted transition and Density range.
_CASES = (
    ("056 / 8547 uniform 0", "base", ("slope",), 85.43757381704287, 32707,
     (.668388324804359, .9591165773877157, .6487297826204903)),
    ("024 / 8547 photo 0", "base", (), 86.78809636168369, 32707,
     (.12768646009653803, .649411676039474, .07126716880885683)),
    ("043 / 5219 photo 1", "rational", (), 71.76960216718697, 32519,
     (.10694225804304755, .4138024763603608, .9531929912836512)),
)


class CompressionTests(TestCase):
    def test_root_and_gradient_at_transition_and_adjacent_floats(self):
        shadow = np.array([case[3] for case in _CASES])[:, None]
        rate = np.array([-.9, -.2, 0., .3, .9])
        join = shadow * (1. - rate)
        points = np.stack((np.nextafter(join, -np.inf), join, np.nextafter(join, np.inf)))
        for shape in (.5, 1., 2.):
            def solve(position):
                return stages._slope_root(position, shadow, shape, rate)

            root, tangent = jax.jit(lambda x: jax.jvp(solve, (x,), (jnp.ones_like(x),)))(points)
            np.testing.assert_allclose(root, np.broadcast_to(shadow, points.shape), rtol=1.e-12)
            np.testing.assert_allclose(tangent, np.broadcast_to(1. / (1. - rate), points.shape), rtol=1.e-12)

    def test_exact_knee_on_both_signed_transition_rows(self):
        for label, law, ranges, shadow, count, controls in _CASES:
            with self.subTest(case=label):
                original = model.Design(compression_id=law, expanded_ranges=ranges)
                positions = list(original.locations)
                positions[5] = shadow
                design = replace(original, locations=tuple(positions))
                z = design.origin.copy()
                z[app.STRENGTH:app.SLOPE + 1] = controls
                theta = model.decode(z, design.mask("aces"), design)
                effective = model.settings(theta, alt_order_knots.knots(design.locations), design)
                probes = balance_checks._stress("C", design.base, effective[:-3])
                ids = [52, 142]
                np.testing.assert_array_equal(probes[ids, 0], [-shadow, shadow])
                # Preserve the probe offsets in the original compiled vector batch.
                offset = count % warp_checks._BLOCK
                rows = np.pad(probes, ((offset, 0), (0, 0)), mode="edge")
                _, _, stage = warp_checks._programs(design, b02_model)
                moved, error, _ = warp_checks._blocks(lambda batch: stage("C", effective, batch), rows)
                np.testing.assert_array_less(error[offset:], ROUNDTRIP_TOLERANCE)
                np.testing.assert_allclose(moved[offset:][ids], probes[ids], atol=1.e-11, rtol=1.e-12)
