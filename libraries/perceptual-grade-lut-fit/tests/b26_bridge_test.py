"""At physical controls the two bridge endpoints must reproduce the native pixel laws."""
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_bridge as bridge, b25_model, b25_a02, f9_model


class BridgeTests(TestCase):
    def test_controls_and_reset(self):
        for i in range(20):
            d = bridge.design(b25_model.design(), i)
            active = d.mask("xyz")
            self.assertEqual(active.sum(), 59 + int("F" in d.order) + 3 * int("C" in d.order))
            np.testing.assert_allclose(bridge.decode(d.origin, active, d), d.reset, atol=1.e-10)
            self.assertEqual(d, bridge.Design.read(d.fields()))

    def test_physical_endpoints(self):
        scene = np.array([[0., 0., 0.], [-.25, 1., .2], [.01, -.2, -.06], [1., .9, .4], [22., 31., 18.]])
        for cell, base in ((0, b25_a02.DESIGN), (15, b25_model.design())):
            d = bridge.design(b25_model.design(), cell)
            z = d.origin.copy()
            z[9:12] += [.015, -.04, .05]
            z[bridge.app.FOLLOW] += .25
            if cell == 0:
                z[bridge.SHOULDER] = [.25, .1, .6]
            else:
                z[-2] = .12
            theta = bridge.decode(z, d.mask("xyz"), d)
            native = (f9_model.render(theta[:-3], scene, design=base, mode="xyz") if cell == 0
                      else b25_model.render(theta, scene, design=base, mode="xyz"))
            got = bridge.render(theta, scene, design=d, mode="xyz")
            np.testing.assert_allclose(got[1], native[1], atol=1.e-9, rtol=1.e-10)
