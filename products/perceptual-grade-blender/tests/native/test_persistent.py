"""Native invariants for caller-owned parameter-image Grade graphs."""

from functools import partial
from importlib.resources import files
import json
from unittest import mock
import unittest

import numpy as np

from color_tools.kernel import (
    ToningSettings,
    AppearanceSettings,
    output_rgb,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
    prepare_update,
)
from color_tools.kernel.grade_bindings import (
    PARAMETER_ACTIVE_BANK,
    PARAMETER_BANK_BINDINGS,
    PARAMETER_GENERATION,
)
from color_tools.kernel.grade_parameters import (
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters,
)
from color_tools.kernel.grade_ui import OUTPUT_INPUTS
from color_tools.kernel.settings import from_pg014
from color_tools.template_build.persistent import build_persistent
from tools.perceptual_grade.reports.native import NativeFixture


def active_settings():
    return Settings(
        warp=Warp6Settings(
            exposure_stops=(.2, -.1, .05, -.15, .1, -.05),
            neutral_protection=.5,
            radial_density=(5., -4., 3., -2., 1., -3.),
            radial_hue_offset=(3., -2., 1., -3., 2., -1.),
            midpoint_density=(.2, -.1, .1, -.2, .1, -.1),
            midpoint_hue=(2., -1., 1., -2., 1., -1.),
        ),
        tone=ToneSettings(
            input_ev=(1., -.25, .5),
            merged_black_level=.25,
        ),
        toning=ToningSettings(
            targets=((1., -.5), (-.5, 1.), (1.5, .5), (.25, -.25), (-1., -.5)),
        ),
        appearance=AppearanceSettings(
            saturation_contrast=1.15,
            saturation_stops=.15,
            shadow_saturation=.75,
            highlight_saturation=-.4,
        ),
    )


def sample_pixels():
    rng = np.random.default_rng(20261206)
    rgb = rng.uniform(-.4, 1.4, (64, 3)).astype(np.float32)
    rgba = np.column_stack((rgb, np.linspace(0., 1., len(rgb), dtype=np.float32)))
    rgba[:4, :3] = ((0., 0., 0.), (.18, .18, .18), (1., 0., 0.), (0., 1., 1.))
    return rgba


def read_pixels(image):
    pixels = np.empty((image.size[1], image.size[0], 4), dtype=np.float32)
    image.pixels.foreach_get(pixels.ravel())
    return pixels


class PersistentTests(unittest.TestCase):
    def test_native_pixels_against_lut_fit_with_and_without_output(self):
        report = json.loads((files("tests.perceptual_grade_blender") / "pg014-fixtures.json").read_text())
        cases = {case["name"]: case for case in report["cases"]}
        for gamut, space in (("ap1", "ACEScg"), ("rec709", "Linear Rec.709"), ("rec2020", "Linear Rec.2020")):
            with self.subTest(space=space):
                self.check_native_output(report, cases, gamut, space)

    def check_native_output(self, report, cases, gamut, space):
        source = cases["mixed"]
        settings, _ = from_pg014(source["controls"], space=space)
        grade = prepare(settings)
        # Blender clamps tiny render dimensions. Fill an 8 × 8 tile so
        # each camera ray addresses exactly one source texel.
        indices = np.arange(max(64, len(source["xyz"]))) % len(source["xyz"])
        rgb = np.asarray(source["xyz"])[indices] @ grade.linear.xyz_to_rgb.T
        values = np.column_stack((rgb, np.linspace(0., 1., len(rgb)))).astype(np.float32)
        for context in ("compositor", "shader"):
            fixture = NativeFixture(grade, values, context, threads=2,
                                    builder=partial(build_persistent, diagnostics=True))
            try:
                tree = (fixture.comp if context == "compositor" else
                        fixture.scene.objects["Evaluation Plane"].active_material.node_tree)
                node = next(n for n in tree.nodes if getattr(n, "node_tree", None) == fixture.built.tree)
                for name in ("mixed", "output_" + gamut):
                    with self.subTest(context=context, case=name):
                        case = cases[name]
                        current, output = from_pg014(case["controls"], space=space,
                                                     compression_enabled=case["gamut"] is not None)
                        self.assertEqual(current, settings)
                        self.assertEqual(case["xyz"], source["xyz"])
                        for field, socket in OUTPUT_INPUTS.items():
                            node.inputs[socket].default_value = float(getattr(output, field))
                        result = fixture.render()
                        np.testing.assert_array_equal(result["alpha"], values[:, 3])
                        np.testing.assert_array_equal(result["valid"], 1.)
                        actual = result["rgb"] @ grade.linear.rgb_to_xyz.T
                        expected = np.asarray(case["expected_xyz"])[indices]
                        error = np.max(np.abs(actual - expected), axis=-1)
                        limit = np.maximum(report["xyz_absolute_floor"],
                                           report["xyz_relative_limit"] * np.max(np.abs(expected), axis=-1))
                        np.testing.assert_array_less(error, limit)
                        # Also bound absolute error for the published test tile.
                        print(f"{context} {space} {name} peak XYZ error {np.max(error):.6g}, "
                              f"maximum fraction of tolerance {np.max(error / limit):.6g}")
                        self.assertLess(np.max(error), 1.e-3)
            finally:
                fixture.close()

    def test_parameter_updates_preserve_graph_identity_and_render_result(self):
        import bpy

        bpy.ops.wm.read_factory_settings(use_empty=True)
        reset = prepare(Settings())
        fixture = NativeFixture(
            reset, sample_pixels(), "compositor",
            builder=partial(build_persistent, diagnostics=True),
        )
        built = fixture.built
        try:
            tree_pointer = built.tree.as_pointer()
            node_pointers = tuple(node.as_pointer() for node in built.tree.nodes)
            image_pointers = tuple(image.as_pointer() for image in built.images)
            self.assertEqual(tuple(built.images[:-1]), tuple(built.parameter_images))
            self.assertEqual(built.images[-1].get("perceptual_grade_nodes_field_role"), "capacity")
            capacity = read_pixels(built.images[-1])
            reset_render = fixture.render()

            settings = active_settings()
            prepared = prepare_update(settings, built.prepared)
            receipt = built.apply(prepared, expected_revision=0)
            active_render = fixture.render()
            expected = output_rgb(prepared.forward_rgb(fixture.values), space=prepared.space)
            np.testing.assert_array_equal(read_pixels(built.images[-1]), capacity)
            self.assertTrue(np.isfinite(active_render["rgb"][0]).all(),
                            "a black pixel with active Toning targets must stay finite")
            np.testing.assert_allclose(active_render["rgb"], expected[:, :3],
                                       rtol=2e-4, atol=3e-5)
            np.testing.assert_array_equal(active_render["alpha"], expected[:, 3])
            expected_pixels = prepare_parameters(prepared).pixels

            self.assertEqual(receipt["revision"], 1)
            self.assertEqual(receipt["changed_fields"], ("parameter",))
            self.assertEqual(tree_pointer, built.tree.as_pointer())
            self.assertEqual(node_pointers, tuple(node.as_pointer() for node in built.tree.nodes))
            self.assertEqual(image_pointers, tuple(image.as_pointer() for image in built.images))
            self.assertEqual(
                tuple(built.tree[key].as_pointer() for key in PARAMETER_BANK_BINDINGS),
                tuple(image.as_pointer() for image in built.parameter_images),
            )
            for image in built.parameter_images:
                np.testing.assert_array_equal(read_pixels(image), expected_pixels)
                self.assertEqual(image[PARAMETER_ROLE], "parameter")
                self.assertEqual(image["_perceptual_grade_parameter_schema"], PARAMETER_SCHEMA)
                self.assertEqual(image[PARAMETER_CONTENT_SIGNATURE],
                                 parameter_content_signature(expected_pixels))
                self.assertTrue(parameter_image_matches(image))

            summary = built.inspect_parameters()
            self.assertEqual(summary["revision"], 1)
            self.assertEqual(summary["active_bank"], 0)
            self.assertEqual(summary["generation"], 1)
            self.assertEqual(built.tree[PARAMETER_ACTIVE_BANK], 0)
            self.assertEqual(built.tree[PARAMETER_GENERATION], 1)

            with self.assertRaisesRegex(ValueError, "revision"):
                built.apply(prepared, expected_revision=0)

            built.apply(reset, expected_revision=1)
            reset_again = fixture.render()
            built.apply(prepared, expected_revision=2)
            active_again = fixture.render()
            for name in ("rgb", "alpha", "valid", "margin", "saturated"):
                np.testing.assert_array_equal(reset_again[name], reset_render[name])
                np.testing.assert_array_equal(active_again[name], active_render[name])
        finally:
            fixture.close()

    def test_partial_parameter_write_rolls_back_pixels_and_revision(self):
        reset = prepare(Settings())
        fixture = NativeFixture(
            reset, sample_pixels(), "compositor",
            builder=partial(build_persistent, diagnostics=True),
        )
        built = fixture.built
        try:
            before_render = fixture.render()
            before_pixels = tuple(read_pixels(image) for image in built.parameter_images)
            prepared = prepare_update(active_settings(), built.prepared)
            write_bank = built._write_bank
            calls = 0

            def fail_after_first_write(image, pixels):
                nonlocal calls
                write_bank(image, pixels)
                calls += 1
                if calls == 1:
                    raise RuntimeError("injected partial parameter write")

            with mock.patch.object(built, "_write_bank", side_effect=fail_after_first_write):
                with self.assertRaisesRegex(RuntimeError, "partial parameter write"):
                    built.apply(prepared, expected_revision=0)

            self.assertTrue(built.valid)
            self.assertEqual(built.revision, 0)
            for image, expected in zip(built.parameter_images, before_pixels):
                np.testing.assert_array_equal(read_pixels(image), expected)
                self.assertTrue(parameter_image_matches(image))
            after_render = fixture.render()
            for name in ("rgb", "alpha", "valid", "margin", "saturated"):
                np.testing.assert_array_equal(after_render[name], before_render[name])

            built.apply(prepared, expected_revision=0)
            self.assertEqual(built.revision, 1)
        finally:
            fixture.close()

    def test_corrupt_parameter_receipt_fails_closed_until_rebuilt(self):
        import bpy

        bpy.ops.wm.read_factory_settings(use_empty=True)
        built = build_persistent(prepare(Settings()), "CompositorNodeTree")
        try:
            prepared = prepare_update(active_settings(), built.prepared)
            image = built.parameter_images[0]
            pixels = read_pixels(image)
            pixels[0, 0, 0] += 1.
            image.pixels.foreach_set(pixels.ravel())
            image.update()

            with self.assertRaisesRegex(ValueError, "requires recovery"):
                built.apply(prepared, expected_revision=0)
            self.assertFalse(built.valid)
            self.assertEqual(built.revision, 0)
        finally:
            built.dispose()


if __name__ == "__main__":
    unittest.main()
