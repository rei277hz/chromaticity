"""Run declared Node, oracle, and browser workloads inside Buck tests."""
from importlib.resources import files
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.sax.saxutils import escape
import zipfile

from web_build.build import stage_product


class RuntimeTests(unittest.TestCase):
    def test_workload(self):
        resources = Path(str(files(__package__)))
        mode = os.environ['WEB_TEST_MODE']
        uses_browser = mode in ('browser', 'browser_gpu', 'acceptance')
        # Chromium appends its profile and singleton socket names to TMPDIR.
        # Use a short private path on the worker to stay within the socket limit.
        with tempfile.TemporaryDirectory(prefix='web-check-', dir='/tmp' if uses_browser else None) as directory:
            root = Path(directory)
            node = str((resources / 'node/bin/node').resolve())
            env = dict(os.environ)
            if uses_browser:
                config = root / 'fonts.conf'
                fonts = escape(str((resources / 'browser-fonts').resolve()))
                config.write_text(
                    f'<fontconfig><dir>{fonts}</dir><cachedir>{escape(directory)}</cachedir></fontconfig>',
                    encoding='utf-8',
                )
                env.update(
                    CHROMIUM=str((resources / 'browser/chrome').resolve()),
                    LD_LIBRARY_PATH=str((resources / 'browser-libraries').resolve()),
                    FONTCONFIG_FILE=str(config),
                    HOME=directory,
                    TEMP=directory,
                    TMP=directory,
                    TMPDIR=directory,
                )
            if mode == 'acceptance':
                with zipfile.ZipFile(resources / 'site.zip') as archive:
                    archive.extractall(root / 'site')
                subprocess.run([node, str(resources / 'acceptance.mjs'), '--site', str(root / 'site'),
                    '--node-modules', str(resources / 'npm/node_modules')], check=True, env=env)
                return
            stage_product(root, resources / 'sources', resources / 'npm', resources / 'core_wasm',
                          resources / 'decomposition_wasm', resources / 'references')
            # Oracle subprocesses must use the same declared interpreter and wheel
            # import closure as this test, rather than system Python packages.
            launcher = root / 'oracle-python'
            import_paths = [str(Path(path).resolve()) for path in sys.path]
            launcher.write_text('#!' + sys.executable + '\nimport sys, runpy\nfrom pathlib import Path\nsys.path[:0] = ' + repr(import_paths) +
                                '\nsys.argv = sys.argv[1:]\nsys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))\n'
                                'runpy.run_path(sys.argv[0], run_name="__main__")\n')
            launcher.chmod(0o755)
            env.update(PYTHON=str(launcher),
                       ESBUILD_BINARY_PATH=str(root / 'node_modules/@esbuild/linux-x64/bin/esbuild'))
            name = {'math': 'picker_math', 'png': 'preview_png', 'ocio': 'ocio_oracle',
                    'browser': 'picker_browser', 'browser_gpu': 'picker_gpu'}[mode]
            subprocess.run([node, '--experimental-strip-types', '--test', 'tests/' + name + '.test.mjs'],
                           cwd=root, env=env, check=True)


if __name__ == '__main__':
    unittest.main()
