"""Run the packaged site's browser acceptance check on the remote worker."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from xml.sax.saxutils import escape
import zipfile


class BrowserTests(unittest.TestCase):
    def test_packaged_editor(self):
        resources = Path(__file__).parent.resolve()
        with tempfile.TemporaryDirectory(prefix="pg-lut-", dir="/tmp") as directory:
            root = Path(directory)
            site = root / "site"
            with zipfile.ZipFile(resources / "site.zip") as archive:
                archive.extractall(site)

            config = root / "fonts.conf"
            fonts = escape(str((resources / "fonts").resolve()))
            config.write_text(
                f"<fontconfig><dir>{fonts}</dir><cachedir>{escape(directory)}</cachedir></fontconfig>",
                encoding="utf-8",
            )
            library_dir = resources / "runtime"
            env = dict(
                os.environ,
                LD_LIBRARY_PATH=str(library_dir.resolve()),
                FONTCONFIG_FILE=str(config),
                HOME=directory,
                TEMP=directory,
                TMP=directory,
                TMPDIR=directory,
            )
            browser_mode = []
            if "PG_LUT_EDITOR_GPU_CASES" in os.environ:
                browser_mode = ["--webgpu", "--cases", os.environ["PG_LUT_EDITOR_GPU_CASES"],
                                "--shader", os.environ["PG_LUT_EDITOR_GPU_SHADER"]]
            subprocess.run([
                str(resources / "node/bin/node"),
                str(resources / "acceptance.mjs"),
                "--site", str(site),
                "--chromium", str(resources / "browser/chrome"),
                "--node-modules", str(resources / "npm/node_modules"),
                *browser_mode,
            ], check=True, env=env, timeout=240 if browser_mode else 120)


if __name__ == "__main__":
    unittest.main()
