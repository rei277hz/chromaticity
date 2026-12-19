"""Compile every localized transform and its helpers with the portable GPU ABI."""
import re
import unittest

from tests.support import oracle
from tests.support.compiler import OPENCL, compile_dctl
from tests.support.dctl import STAGES, LOCALES, body, controls, entry


class PortabilityTests(unittest.TestCase):
    def test_localized_entry_and_helpers_compile(self):
        for stage in STAGES:
            for locale in LOCALES:
                source = oracle.source(stage, locale)
                # UI globals exist only inside Resolve's entry point. Using macros
                # here checks integer/float types without OpenCL global variables.
                macros = []
                for item in controls(source):
                    default = item["default"]
                    value = f"{default}f" if item["type"] == "DCTLUI_SLIDER_FLOAT" else str(int(default))
                    macros.append(f"#define {item['name']} {value}")
                program = body(source) + "\n" + "\n".join(macros) + "\n" + entry(source)
                for lang in ("cl", "cpp"):
                    with self.subTest(stage=stage, locale=locale, language=lang):
                        result = compile_dctl(lang, program)
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_reserved_names_or_undocumented_intrinsics(self):
        reserved = {"kernel", "vertex", "fragment", "device", "constant", "thread",
                    "threadgroup", "threadgroup_imageblock", "ray_data", "object_data"}
        supported = set(re.findall(r"^#define (_\w+)", OPENCL, re.M))
        for stage in STAGES:
            with self.subTest(stage=stage):
                source = re.sub(r"//[^\n]*|/\*.*?\*/", "", body(oracle.source(stage)), flags=re.S)
                self.assertFalse(set(re.findall(r"\b\w+\b", source)) & reserved)
                calls = set(re.findall(r"\b(_[A-Za-z]\w*)\s*\(", source))
                self.assertFalse(calls - supported, calls - supported)
                # Resolve UI injection can make bare helper identifiers collide with controls.
                source = re.sub(r"typedef\s+struct\s*\{[^}]*\}\s*\w+\s*;", "", source)
                source = re.sub(r"\.\s*\w+", "", source)
                self.assertFalse(set(re.findall(r"\b\w+\b", source))
                                 & {item["name"] for item in oracle.ui(stage)})
