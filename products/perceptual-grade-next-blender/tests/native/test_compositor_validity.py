"""Exercise finite-result routing in final renders without Grade math.

Blender promotes requested AUTO precision to Full for final renders. Live
Viewer acceptance separately checks actual half-image materialization.
"""

import os
import unittest
from functools import partial
from unittest.mock import patch

import bpy
import numpy as np

from color_tools.kernel import OutputSettings, Settings, prepare
from color_tools.perceptual_grade_reference import cube, cube_guard, model
from color_tools.template_build.compositor_output import finite_color
from color_tools.template_build.graph import BuiltGrade, Graph, count_nodes
from color_tools.template_build.stage2_graph import build_stage2_group
from tools.perceptual_grade.reports.native import NativeFixture


def packaged_shader_with_zero_seed(grade, tree_type):
    from color_tools.kernel.node_templates import instantiate_grade
    from color_tools.kernel.stage2_bindings import TEMPLATE_IMAGE_ROLE, TEMPLATE_IMAGE_ROLE_BOUNDARY

    instance = instantiate_grade(grade, tree_type)
    # An ineffective estimate forces this disposable shader to search the ray.
    seed, = [image for image in instance.images
             if image.get(TEMPLATE_IMAGE_ROLE) == TEMPLATE_IMAGE_ROLE_BOUNDARY]
    pixels = np.zeros((len(seed.pixels) // 4, 4), dtype=np.float32)
    pixels[:, 3] = 1.
    seed.pixels.foreach_set(pixels.ravel())
    seed.update()
    return instance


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
            builder=lambda grade, tree_type: build_stage2_group(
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

    def test_standalone_grade_projects_in_acescg_and_preserves_legal_faces(self):
        probes = np.asarray((
            (0., 0., 0., .25), (1024., 1024., 1024., .5), (0., 4., 1., .75),
            (.25, .5, .75, 1.), (-2., -2., -2., .25), (1800., 1800., 1800., .5),
            (8., -1., 1., .75), (1., 8., -1., 1.), (-1., 1., 8., .25),
            (1200., 500., 500., .125), (500., 1200., 500., .375), (500., 500., 1200., .625),
        ), dtype=np.float32)
        values = np.tile(np.asarray((.25, .5, .75, .75), dtype=np.float32), (64, 1))
        values[:len(probes)] = probes
        prepared = prepare(Settings(space="ACEScg", output=OutputSettings(density=0.)),
                           full_fields=True)
        reference = model.Model(model.Settings(output_density=dict(amount=0.)), "ACEScg")
        unbounded = reference.forward_native(probes[6:, :3])
        physical = reference.encode_cones(unbounded @ np.linalg.inv(reference.native_matrix).T)
        white = reference.encode_cones(np.full((1, 3), 1024.)).ja.item()
        boundary = cube.Context(white, reference.fl, reference.aw, reference.native_matrix, {})
        with patch.object(cube.Context, "capacity", return_value=0.):
            _, _, expected = cube_guard.guard(boundary, physical.q, physical.ja * np.abs(physical.ja))

        emitted = partial(build_stage2_group, diagnostics=True)
        routes = [("compositor", "CYCLES", emitted)]
        if os.environ.get("PG_COMPOSITOR_VALIDITY_GPU") == "1":
            from .template_support import production_fixture_builder
            routes.append(("shader", "BLENDER_EEVEE",
                           production_fixture_builder(packaged_shader_with_zero_seed)))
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
                np.testing.assert_array_equal(rgb[:4], probes[:4, :3])
                np.testing.assert_array_equal(rgb[4:6], ((0.,) * 3, (1024.,) * 3))
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)))
                projected = rgb[6:len(probes)]
                np.testing.assert_allclose(projected, expected, rtol=3e-4, atol=1e-4)
                restored = reference.encode_cones(projected @ np.linalg.inv(reference.native_matrix).T)
                interior = ((physical.ja > 0.) & (physical.ja < white)
                            & (np.hypot(physical.q[:, 1], physical.q[:, 2]) > 0.))
                np.testing.assert_allclose(restored.ja[interior], physical.ja[interior],
                                           rtol=2e-4, atol=2e-2)
                source_hue = np.arctan2(physical.q[interior, 2], physical.q[interior, 1])
                actual_hue = np.arctan2(restored.q[interior, 2], restored.q[interior, 1])
                hue_error = np.angle(np.exp(1j * (actual_hue - source_hue)))
                np.testing.assert_allclose(hue_error, 0., rtol=0., atol=3e-5)


if __name__ == "__main__":
    unittest.main()
