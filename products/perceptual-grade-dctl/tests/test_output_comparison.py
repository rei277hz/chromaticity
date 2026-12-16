"""Compare the extracted, offline page against the float64 Output oracle."""
from importlib.resources import files
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import numpy as np

from pg_book_diagrams.render import browser_environment
from tests.support import cone_reference as cone


def probes():
    # Compare in physical chart coordinates, reconstructing the output from XYZ.
    angles = [0., .01, 30., 60., 90., 150., 210., 270., 330., 359.99, 360.]
    levels = np.array([.01, 7., 10., 29., 83., 99.99, 100.01, 985., 1090., 1120., -45.])
    radii = np.array([31., 10., 52., 360., 75., 280., 95., 800., 405., 900., 210.])
    offsets = [-82., 41., -12., 22., 57., -43.]
    for gamut in range(3):
        knots, lightness = cone.focus_table(gamut)
        cases = [
            (-.45, 2., 4., .25, [0.] * 6, .45, 10., 985.),
            (-1., .9, 1., 1., offsets, 1., 10., 985.),
            (1., .9, .2, .25, [-100.] * 6, 1., 70., 500.),
            (0., .4, 0., 1., offsets, .4, 1., 2.),
            (.4, .24, 1.65, 4., offsets, .43, 46., 935.),
            (-.4, 0., 2., .25, [100.] * 6, .4, 25., 300.),
            (.4, .2, 1.1, 1., [-100.] * 6, .4, 25., 300.),
            (.1, .1, .8, .6, [99., 88., 94., 92., 91., 97.], .45, 8., 75.),
        ]
        for index, (slope, k, q, distance, adjustments, maximum, shadow, highlight) in enumerate(cases):
            hue = np.roll(angles, 2 * index)
            focus = cone.focus_j((knots, lightness), hue, adjustments, cone.CUBE_WHITE_J)
            wire = cone.response(levels, radii * np.cos(np.deg2rad(hue)), radii * np.sin(np.deg2rad(hue)))
            handles = [(v + 100.) / 2. for v in adjustments]
            direct = cone.direct_focus_j(hue, handles)
            for kind in ("slope", "focus", "direct"):
                steering = (dict(slope=slope) if kind == "slope" else
                            dict(distance=distance, handles=handles, maximum=maximum) if kind == "direct" else
                            dict(distance=distance, offsets=adjustments, maximum=maximum))
                xyz = cone.output(wire, knee=k, amount=q, gamut=gamut, limit=False,
                                  shadow=shadow, highlight=highlight, **steering)
                chart = cone.appearance(cone.from_xyz(xyz))
                for i, level in enumerate(levels):
                    yield dict(kind=kind, gamut=gamut, hue=hue[i], C=radii[i], J=level,
                               offsets=adjustments, handles=handles, slope=slope, k=k, q=q, distance=distance,
                               maximum=maximum, shadow=shadow, highlight=highlight,
                               F=direct[i] if kind == "direct" else focus[i], c=np.linalg.norm(chart.q[i, 1:]), j=chart.ja[i])


class OutputComparisonTests(unittest.TestCase):
    def test_offline_browser(self):
        resources = Path(files(__package__) / "site.zip").parent
        browser = Path(files("pg_book_diagram_tests") / "node").parent
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with zipfile.ZipFile(resources / "site.zip") as archive:
                self.assertCountEqual(archive.namelist(), ["index.html", "LICENSE-MIT", "LICENSE-APACHE"])
                archive.extractall(root)
            page = root / "index.html"
            self.assertEqual(page.read_bytes(), (resources / "index.html").read_bytes())
            with browser_environment(browser / "native-runtime", browser / "fonts") as env:
                subprocess.run([
                    browser / "node/bin/node", resources / "browser.mjs", browser / "chromium/chrome",
                    browser / "npm/node_modules", page,
                ], check=True, env=env, input=json.dumps(list(probes())), text=True, timeout=100)
