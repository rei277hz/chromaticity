"""Compile both localized transforms with the portable GPU ABI."""
import re
import unittest

from tests.support import oracle
from tests.support.compiler import OPENCL, compile_dctl
from tests.support.dctl import FLOAT_TYPES, LOCALES, body, controls, entry


class PortabilityTests(unittest.TestCase):
    def test_localized_entry_and_helpers_compile(self):
        for locale in LOCALES:
            source = oracle.source(locale)
            # Resolve injects control names inside transform. Compile floating
            # value boxes as floats too, including defaults such as 0.8.
            macros = []
            for item in controls(source):
                default = item["default"]
                value = f"{default}f" if item["type"] in FLOAT_TYPES else str(int(default))
                macros.append(f"#define {item['name']} {value}")
            program = body(source) + "\n" + "\n".join(macros) + "\n" + entry(source)
            for lang in ("cl", "cpp"):
                with self.subTest(locale=locale, language=lang):
                    result = compile_dctl(lang, program)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_no_reserved_names_or_undocumented_intrinsics(self):
        reserved = {"kernel", "vertex", "fragment", "device", "constant", "thread",
                    "threadgroup", "threadgroup_imageblock", "ray_data", "object_data"}
        supported = set(re.findall(r"^#define (_\w+)", OPENCL, re.M))
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", body(oracle.source()), flags=re.S)
        self.assertFalse(set(re.findall(r"\b\w+\b", source)) & reserved)
        calls = set(re.findall(r"\b(_[A-Za-z]\w*)\s*\(", source))
        self.assertFalse(calls - supported, calls - supported)
        self.assertFalse(set(re.findall(r"\b\w+\b", source))
                         & {item["name"] for item in oracle.ui()})
