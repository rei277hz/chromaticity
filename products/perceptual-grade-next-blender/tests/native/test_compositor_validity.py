"""Exercise finite-result routing in final renders without Grade math.

Blender promotes requested AUTO precision to Full for final renders. Live
Viewer acceptance separately checks actual half-image materialization.
"""

import os
import unittest
from functools import partial

import bpy
import numpy as np

from color_tools.kernel import Settings, prepare
from color_tools.perceptual_grade_reference import output_rgb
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
    def assert_outputs(self, values, expected, *, observe_state=False):
        modes = [("CPU", "FULL")]
        if os.environ.get("PG_COMPOSITOR_VALIDITY_GPU") == "1":
            import gpu
            bpy.context.preferences.system.gpu_backend = "OPENGL"
            gpu.init()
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
        prepared = prepare(Settings(), full_fields=True)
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

    def test_standalone_grade_limits_acescg_deficits_and_preserves_peak(self):
        probes = np.asarray((
            (0., 0., 0., .25), (1024., 1024., 1024., .5), (0., 4., 1., .75),
            (.25, .5, .75, 1.), (-2., -2., -2., .25), (1800., 1800., 1800., .5),
            (8., -1., 1., .75), (1., 8., -1., 1.), (-1., 1., 8., .25),
            (131072., 32768., -16., .25), (65504., 65504., 65504., .5),
            (1200., 500., 500., .125), (500., 1200., 500., .375), (500., 500., 1200., .625),
        ), dtype=np.float32)
        values = np.tile(np.asarray((.25, .5, .75, .75), dtype=np.float32), (64, 1))
        values[:len(probes)] = probes
        prepared = prepare(Settings(space="ACEScg"), full_fields=True)
        expected = output_rgb(probes[:, :3])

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
