"""Native invariants for caller-owned parameter-image Grade graphs."""

from functools import partial
from unittest import mock
import unittest

import numpy as np

from color_tools.kernel import (
    AdaptanceSettings,
    AppearanceSettings,
    OutputSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
    prepare_update,
)
from color_tools.kernel.stage2_bindings import (
    PARAMETER_ACTIVE_BANK,
    PARAMETER_BANK_BINDINGS,
    PARAMETER_GENERATION,
    TEMPLATE_IMAGE_ROLE,
    TEMPLATE_IMAGE_ROLE_BOUNDARY,
)
from color_tools.kernel.stage2_parameters import (
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters,
)
from color_tools.template_build.persistent import build_persistent
from tools.perceptual_grade.reports.native import NativeFixture


def active_settings():
    return Settings(
        warp=Warp6Settings(
            exposure_stops=(.2, -.1, .05, -.15, .1, -.05),
            half_influence_saturation=.5,
            radial_spread=(5., -4., 3., -2., 1., -3.),
            radial_hue_offset=(3., -2., 1., -3., 2., -1.),
            perpendicular_spread=(2., -1., 1., -2., 1., -1.),
            perpendicular_hue_offset=(2., -1., 1., -2., 1., -1.),
        ),
        tone=ToneSettings(
            input_nits=(8., 40., 235., 1150.),
            black_compression_nits=.25,
        ),
        adaptance=AdaptanceSettings(
            targets=((1., -.5), (-.5, 1.), (1.5, .5), (-1., -.5)),
        ),
        appearance=AppearanceSettings(
            saturation_gain=1.2,
            saturation_contrast=1.15,
            saturation_pivot=.45,
            shadow_chroma=.1,
            highlight_chroma=-.1,
            tone_crossover=.5,
            tone_crossover_width=.75,
        ),
        output=OutputSettings(
            density=.1,
            density_pivot=.7,
            saturation_compression=True,
            saturation_knee=.5,
            saturation_ceiling=1.1,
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
    def test_parameter_updates_preserve_graph_identity_and_render_result(self):
        import bpy

        bpy.ops.wm.read_factory_settings(use_empty=True)
        reset = prepare(Settings(), full_fields=True)
        fixture = NativeFixture(
            reset, sample_pixels(), "compositor",
            builder=partial(build_persistent, diagnostics=True),
        )
        built = fixture.built
        try:
            tree_pointer = built.tree.as_pointer()
            node_pointers = tuple(node.as_pointer() for node in built.tree.nodes)
            image_pointers = tuple(image.as_pointer() for image in built.images)
            boundary_image, = (
                image for image in built.images
                if image.get(TEMPLATE_IMAGE_ROLE) == TEMPLATE_IMAGE_ROLE_BOUNDARY
            )
            boundary_pixels = read_pixels(boundary_image)
            self.assertEqual(set(built.images), {*built.parameter_images, boundary_image})
            reset_render = fixture.render()

            settings = active_settings()
            prepared = prepare_update(settings, built.prepared)
            receipt = built.apply(prepared, expected_revision=0)
            active_render = fixture.render()
            expected = prepared.forward_rgb(fixture.values)
            self.assertTrue(np.isfinite(active_render["rgb"][0]).all(),
                            "a black pixel with active Adaptance targets must stay finite")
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
            np.testing.assert_array_equal(read_pixels(boundary_image), boundary_pixels)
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
        reset = prepare(Settings(), full_fields=True)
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
        built = build_persistent(prepare(Settings(), full_fields=True), "CompositorNodeTree")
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
