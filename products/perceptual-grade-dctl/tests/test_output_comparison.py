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
    handles = [9., 71., 44., 61., 79., 28.]
    cases = [
        # k, q, handles, maximum, distance, shadow, highlight, density
        (2., 4., [0.] * 6, .45, .25, 10., 985., 1.),
        (.9, 1., handles, 1., 1., 10., 985., 1.),
        (.91, .2, [0.] * 6, .98, .25, 70., 500., .83),
        (.4, 0., handles, .4, 1., 1., 2., .4),
        (.24, 1.65, handles, .43, 4., 46., 935., 0.),
        (0., 2., [100.] * 6, .4, .25, 25., 300., .4),
        (.2, 1.1, [0.] * 6, .4, 1., 25., 300., .4),
        (.1, .8, [99., 88., 94., 92., 91., 97.], .45, .6, 8., 75., .45),
    ]
    for index, (k, q, anchors, maximum, distance, shadow, highlight, density) in enumerate(cases):
        hue = np.roll(angles, 2 * index)
        wire = cone.response(levels, radii * np.cos(np.deg2rad(hue)), radii * np.sin(np.deg2rad(hue)))
        focus = cone.direct_focus_j(hue, anchors)
        for kind in ("direct", "density"):
            if kind == "density":
                steering = dict(maximum=density * min(1., .9 / k) if k else density)
                controls = dict(focusDensity=density)
            else:
                steering = dict(maximum=maximum, distance=distance, shadow=shadow, highlight=highlight)
                controls = dict(maximumSlope=maximum, focusDistance=distance,
                                shadowSlopeTransition=shadow, highlightSlopeTransition=highlight)
            xyz = cone.output(wire, knee=k, amount=q, handles=anchors, limit=False, **steering)
            chart = cone.appearance(cone.from_xyz(xyz))
            for i, level in enumerate(levels):
                yield dict(kind=kind, hue=hue[i], C=radii[i], J=level, handles=anchors,
                           controls=controls, k=k, q=q, F=focus[i],
                           c=np.linalg.norm(chart.q[i, 1:]), j=chart.ja[i])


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
