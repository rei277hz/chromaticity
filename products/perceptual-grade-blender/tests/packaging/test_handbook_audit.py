"""Audit the published handbook as documentation of Perceptual Grade."""

from io import BytesIO
from importlib.resources import files
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

from product_build.handbook_audit import (
    EDITIONS, PUBLISHED_PACKAGES, _check_image, audit_artifacts, audit_sources,
)


class HandbookAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator_buck = Path(files("tests.perceptual_grade_blender") / "generators.BUCK")
        cls.resources = cls.generator_buck.parent

    def test_active_manual_and_all_published_formats(self):
        root = self.resources
        source = audit_sources(root / "book_sources", self.generator_buck)
        chapters = (
            "README.md", "guide/install.md", "guide/workflow.md", "guide/linear.md",
            "guide/tone.md", "guide/color.md", "guide/shared-grades.md",
            "guide/working-white.md", "guide/inverse-stack.md", "guide/render-methods.md",
            "reference/license.md",
        )
        self.assertCountEqual(source["manual_chapters"], [
            f"{language}/{chapter}" for language in ("en", "zh-Hans") for chapter in chapters
        ])
        evidence = audit_artifacts(
            root / "site", root / "site.zip",
            {name: root / "print-exports" / name for name in EDITIONS},
        )
        self.assertEqual(evidence["animated_images"], 0)
        self.assertEqual(set(evidence["editions"]), {
            "user-manual-en", "user-manual-zh-Hans", "technical-report-en",
        })

    def test_animation_detection_uses_frames_and_svg_operations(self):
        still = BytesIO()
        Image.new("RGB", (1, 1), "red").save(still, format="PNG")
        self.assertTrue(_check_image("still.png", still.getvalue()))
        animation = BytesIO()
        Image.new("RGB", (1, 1), "red").save(
            animation, format="GIF", save_all=True,
            append_images=[Image.new("RGB", (1, 1), "blue")],
            duration=100, loop=0,
        )
        with self.assertRaisesRegex(ValueError, "Animated raster"):
            _check_image("two-frames.gif", animation.getvalue())
        with self.assertRaisesRegex(ValueError, "Animated SVG"):
            _check_image(
                "motion.svg",
                b'<svg xmlns="http://www.w3.org/2000/svg"><animate attributeName="x"/></svg>',
            )

    def test_source_audit_rejects_a_new_install_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "book"
            shutil.copytree(self.resources / "book_sources", root, copy_function=shutil.copyfile)
            with (root / "src/guide/install.md").open("a", encoding="utf-8") as install:
                install.write("\n[Extra package](../downloads/extra.zip)\n")
            with self.assertRaisesRegex(ValueError, "unapproved package ZIP"):
                audit_sources(root, self.generator_buck)

    def test_each_title_identifies_both_hosts(self):
        for directory in ("src", "zh-Hans"):
            for host in ("Blender", "DaVinci Resolve"):
                with self.subTest(directory=directory, host=host), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary) / "book"
                    shutil.copytree(self.resources / "book_sources", root, copy_function=shutil.copyfile)
                    intro = root / directory / "README.md"
                    title, body = intro.read_text(encoding="utf-8").split("\n", 1)
                    intro.write_text(title.replace(host, "") + "\n" + body, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Manual title must identify both hosts"):
                        audit_sources(root, self.generator_buck)

    def test_license_requires_both_published_package_links(self):
        for package in PUBLISHED_PACKAGES:
            with self.subTest(package=package), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "book"
                shutil.copytree(self.resources / "book_sources", root, copy_function=shutil.copyfile)
                license_page = root / "zh-Hans/reference/license.md"
                body = license_page.read_text(encoding="utf-8")
                license_page.write_text(body.replace("../downloads/" + package, "#"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Missing published package link"):
                    audit_sources(root, self.generator_buck)
