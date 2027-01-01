"""Exercise finite-result routing in isolated selectors and complete Grades.

Blender promotes requested AUTO precision to Full for final renders. Live
Viewer acceptance separately checks actual half-image materialization.
"""

import os
import unittest
from functools import partial

import bpy
import numpy as np

from color_tools.kernel import LinearSettings, Settings, prepare
from color_tools.kernel.grade_ui import OUTPUT_INPUTS
from color_tools.template_build.compositor_output import finite_color
from color_tools.template_build.graph import BuiltGrade, Graph, count_nodes
from color_tools.template_build.grade_graph import build_grade_group
from tools.perceptual_grade.reports.native import NativeFixture


def finite_selector_builder(prepared, tree_type, *, observe_state=False):
    tree = bpy.data.node_groups.new("Finite output selector", tree_type)
    graph = Graph(tree, prepared)
    tree.interface.new_socket(name="Color", in_out="INPUT", socket_type="NodeSocketColor")
    tree.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    for name in ("Alpha", "Decode Valid", "Pole Margin"):
        tree.interface.new_socket(name=name, in_out="OUTPUT", socket_type="NodeSocketFloat")
    source = tree.nodes.new("NodeGroupInput")
    output = tree.nodes.new("NodeGroupOutput")
    if observe_state:
        selected, valid = finite_color(
            graph, graph.vector((.2, .3, .4)),
            observed=graph.split(source.outputs["Color"]),
        )
    else:
        selected, valid = finite_color(graph, source.outputs["Color"])
    separate = graph.node("CompositorNodeSeparateColor")
    separate.mode = "RGB"
    graph.connect(source.outputs["Color"], separate.inputs["Image"])
    alpha = separate.outputs["Alpha"]
    restore = graph.node("CompositorNodeSetAlpha")
    restore.inputs["Type"].default_value = "Replace Alpha"
    graph.connect(selected, restore.inputs["Image"])
    graph.connect(alpha, restore.inputs["Alpha"])
    for name, value in (("Color", restore.outputs["Image"]), ("Alpha", alpha),
                        ("Decode Valid", valid), ("Pole Margin", 1.)):
        graph.connect(value, output.inputs[name])
    return BuiltGrade(tree, (), (), prepared, count_nodes(tree, ()))


class CompositorValidityTests(unittest.TestCase):
    @staticmethod
    def compositor_device():
        if os.environ.get("PG_COMPOSITOR_VALIDITY_GPU") != "1":
            return "CPU"
        import gpu
        bpy.context.preferences.system.gpu_backend = "OPENGL"
        gpu.init()
        return "GPU"

    def assert_outputs(self, values, expected, *, observe_state=False):
        modes = [("CPU", "FULL")]
        if self.compositor_device() == "GPU":
            # AUTO is a final-render request here; effective precision is Full.
            modes += [("GPU", "FULL"), ("GPU", "AUTO")]
        for device, precision in modes:
            with self.subTest(device=device, precision=precision):
                fixture = NativeFixture(prepare(), values, "compositor",
                                        device=device, precision=precision,
                                        builder=lambda prepared, tree_type: finite_selector_builder(
                                            prepared, tree_type, observe_state=observe_state))
                try:
                    actual = fixture.render()
                finally:
                    fixture.close()
                np.testing.assert_array_equal(actual["rgb"], expected)
                np.testing.assert_array_equal(actual["valid"], (1., 0., 0., 0., 1.))
                np.testing.assert_array_equal(actual["alpha"], values[:, 3])

    def test_invalid_pixels_return_magenta_and_preserve_alpha(self):
        values = np.asarray(((.2, .3, .4, .25), (np.inf, .3, .4, .5),
                             (.2, np.nan, .4, .75), (.2, .3, -np.inf, 1.),
                             (0., 0., 0., .125)), dtype=np.float32)
        expected = values[:, :3].copy()
        expected[1:4] = (1., 0., 1.)
        self.assert_outputs(values, expected)

    def test_invalid_observed_state_cannot_publish_a_finite_projection(self):
        values = np.asarray(((1., 2., 3., .25), (np.inf, 2., 3., .5),
                             (1., np.nan, 3., .75), (1., 2., -np.inf, 1.),
                             (0., 0., 0., .125)), dtype=np.float32)
        expected = np.tile(np.asarray((.2, .3, .4), dtype=np.float32), (5, 1))
        expected[1:4] = (1., 0., 1.)
        self.assert_outputs(values, expected, observe_state=True)

    def test_production_grade_rejects_nonfinite_pixels_and_preserves_alpha(self):
        values = np.asarray(((.2, .3, .4, .25), (np.inf, .3, .4, .5),
                             (.2, np.nan, .4, .75), (.2, .3, -np.inf, 1.),
                             (0., 0., 0., .125)), dtype=np.float32)
        prepared = prepare(Settings())
        fixture = NativeFixture(
            prepared,
            values,
            "compositor",
            builder=lambda grade, tree_type: build_grade_group(
                grade, tree_type, diagnostics=True,
            ),
        )
        try:
            actual = fixture.render()
        finally:
            fixture.close()

        np.testing.assert_array_equal(actual["rgb"][1:4],
                                      np.tile((1., 0., 1.), (3, 1)))
        np.testing.assert_array_equal(actual["valid"], (1., 0., 0., 0., 1.))
        np.testing.assert_array_equal(actual["alpha"], values[:, 3])

    def test_active_grade_continues_past_the_closed_pole_and_rejects_overflow(self):
        grade = prepare(Settings(linear=LinearSettings(exposure=1.)))
        # An exposure-only edit exercises both sides of the response join without
        # changing chroma. Only overflow of the exposed input should fail.
        join = 27.13 ** (1. / .42) / grade.fl
        levels = np.array((0., .18, -.18, join * .99, join, join * 1.01, -2. * join))
        neutral = np.repeat(levels[:, None], 3, axis=1)
        mixed = join * np.array(((1.5, .8, -.5), (-.8, -1.5, 2.)))
        cones = np.vstack((neutral, mixed, (1.e24,) * 3, (5.e38,) * 3))
        values = np.column_stack((cones @ grade.from_cones.T / 2.,
                                  np.arange(1, len(cones) + 1) / 16.)).astype(np.float32)
        fixture = NativeFixture(grade, values, "compositor", device=self.compositor_device(),
                                builder=partial(build_grade_group, diagnostics=True))
        try:
            instance = next(node for node in fixture.comp.nodes
                            if getattr(node, "node_tree", None) == fixture.built.tree)
            instance.inputs[OUTPUT_INPUTS["compression_coefficient"]].default_value = 0.
            actual = fixture.render()
        finally:
            fixture.close()
        power = (grade.fl * np.max(np.abs(cones[:-1]), axis=1)) ** .42
        np.testing.assert_allclose(actual["margin"][:-1], 10852. / (27.13 + power), rtol=2.e-5)
        np.testing.assert_allclose(actual["rgb"][:-1], values[:-1, :3] * 2., rtol=2.e-5)
        np.testing.assert_array_equal(actual["valid"][:-1], 1.)
        self.assertFalse(actual["margin"][-1] > 0.)
        self.assertEqual(actual["valid"][-1], 0.)
        np.testing.assert_array_equal(actual["rgb"][-1], (1., 0., 1.))
        np.testing.assert_array_equal(actual["alpha"], values[:, 3])
        np.testing.assert_array_equal(actual["embedded_alpha"], values[:, 3])

    def test_clip_negative_preserves_positive_channels_and_peak(self):
        probes = np.asarray((
            (0., 0., 0., .25), (1024., 1024., 1024., .5), (0., 4., 1., .75),
            (.25, .5, .75, 1.), (-2., -2., -2., .25), (1800., 1800., 1800., .5),
            (8., -1., 1., .75), (1., 8., -1., 1.), (-1., 1., 8., .25),
            (131072., 32768., -16., .25), (65504., 65504., 65504., .5),
            (1200., 500., 500., .125), (500., 1200., 500., .375), (500., 500., 1200., .625),
        ), dtype=np.float32)
        values = np.tile(np.asarray((.25, .5, .75, .75), dtype=np.float32), (64, 1))
        values[:len(probes)] = probes
        prepared = prepare(Settings(space="ACEScg"))
        expected = np.maximum(probes[:, :3], 0.)

        emitted = partial(build_grade_group, diagnostics=True)
        routes = [("compositor", "CYCLES", emitted)]
        if os.environ.get("PG_COMPOSITOR_VALIDITY_GPU") == "1":
            from color_tools.kernel.node_templates import instantiate_grade
            from .template_support import production_fixture_builder
            routes.append(("shader", "BLENDER_EEVEE",
                           production_fixture_builder(instantiate_grade)))
        else:
            routes.insert(0, ("shader", "CYCLES", emitted))
        for context, engine, builder in routes:
            with self.subTest(context=context, engine=engine):
                fixture = NativeFixture(prepared, values, context, engine=engine,
                                        builder=builder, threads=2)
                try:
                    tree = (fixture.comp if context == "compositor" else
                            fixture.scene.objects["Evaluation Plane"].active_material.node_tree)
                    instance = next(node for node in tree.nodes
                                    if getattr(node, "node_tree", None) == fixture.built.tree)
                    coefficient = instance.inputs[OUTPUT_INPUTS["compression_coefficient"]]
                    self.assertEqual(coefficient.default_value, 1.)
                    coefficient.default_value = 0.
                    control = instance.inputs[OUTPUT_INPUTS["clip_negative"]]
                    self.assertEqual(control.default_value, 0.)
                    control.default_value = 1.
                    actual = fixture.render()
                finally:
                    fixture.close()
                rgb = actual["rgb"]
                np.testing.assert_array_equal(actual["alpha"][:len(probes)], probes[:, 3])
                np.testing.assert_array_equal(actual["valid"], np.ones(len(values)))
                np.testing.assert_allclose(rgb[:len(probes)], expected, rtol=3e-4, atol=1e-4)
                np.testing.assert_array_equal(rgb[:len(probes)].max(axis=1),
                                              np.maximum(0., probes[:, :3].max(axis=1)))


if __name__ == "__main__":
    unittest.main()
