"""Integration checks for generated media and stable source provenance."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pg_book_generators import check_demos, check_favicon, check_intro
from pg_book_generators.figure_common import manifest
RESOURCES = Path(__file__).with_name('test_resources')


class GeneratorsTest(unittest.TestCase):
    def test_current_reference_and_blender_figure_data(self):
        root = RESOURCES / 'figures'
        data = json.loads((root / 'numerical-data.json').read_text())
        self.assertEqual(data['model'], 'PG 0.1.3')
        self.assertEqual(data['white_contrast_values'], [-2, 0, 1, 2])
        self.assertEqual(data['lut_size'], 65)
        self.assertEqual(data['lut_preview_size'], 33)
        self.assertEqual(data['lut_minimum'], 0.0)
        self.assertEqual(data['lut_maximum'], 1024.0)
        self.assertEqual(data['warp_exposure_effectiveness'], {
            'neutral_protection': 0.25})
        self.assertEqual(set(data['toning']), {'targets'})
        np.testing.assert_allclose(data['toning_target_anchors'][:3],
                                   [4.46149896, 18.11063301, 52.43044847], atol=5e-9, rtol=0)
        self.assertEqual(data['output_rgb_compression'], {
            'channel': 'red', 'peak': 1.0, 'gamut': 'ap1',
            'knees': [0.4, 0.6, 0.8], 'strength': 1.,
            'clip_negative': True})
        self.assertEqual(data['appearance_example'], {
            'saturation_contrast': 0.7,
            'shadow_saturation': 0.5})
        # These samples catch an incorrect shadow anchor or passing normalized
        # J to the reference API, which takes appearance units.
        self.assertEqual(data['tone_input_nits'], [203. * 2.**-12.5, 203. * .18, 1000.])
        np.testing.assert_allclose(data['tone_targets'][3:], [1., 2.06872036], atol=5e-9, rtol=0)
        curves = np.genfromtxt(root / 'tables/tone-curves.dat', names=True)
        landmarks = np.genfromtxt(root / 'tables/tone-landmarks.dat', names=True)
        for i in range(4):
            np.testing.assert_allclose(np.interp(landmarks['x'], curves['x'], curves[f'fit{i}']),
                                       data['tone_targets'], atol=2.e-12, rtol=0.)
        self.assertGreater(curves['fit3'][-1], 2.)
        self.assertGreater(landmarks['x'][-1], landmarks['y'][-1])
        shadows = np.genfromtxt(root / 'tables/toe-lift.dat', names=True)
        for index, lift in enumerate((0., 0., 0., 6., 12.)):
            self.assertAlmostEqual(shadows[f'curve{index}'][0], lift)
            self.assertAlmostEqual(shadows[f'curve{index}'][-1], shadows['x'][-1])
        self.assertLess(shadows['curve0'][180], shadows['curve1'][180])
        self.assertGreater(shadows['curve2'][180], shadows['curve1'][180])
        tone = np.genfromtxt(root / 'tables/tone-saturation.dat', names=True)
        np.testing.assert_allclose(tone['output_saturation'], tone['input_saturation'], atol=1e-13)
        toning = np.genfromtxt(root / 'tables/toning-targets.dat', names=True)
        self.assertEqual((toning['a'][0], toning['b'][0]), (0., 0.))
        appearance = np.genfromtxt(root / 'tables/appearance-chroma.dat', names=True)
        self.assertTrue(np.all(np.diff(appearance['height100']) > 0.))
        warp = np.genfromtxt(root / 'tables/warp-exposure-effectiveness.dat', names=True)
        np.testing.assert_allclose(
            warp['effectiveness'], warp['saturation']**2 /
            (warp['saturation']**2 + .25**2), atol=1e-13)
        self.assertEqual(warp['effectiveness'][0], 0.)
        self.assertGreater(warp['effectiveness'][-1], .98)
        output = np.genfromtxt(root / 'tables/output-rgb-compression.dat', names=True)
        ratio = output['input_ratio']
        np.testing.assert_allclose(output['hard_limit'], np.minimum(ratio, 1.), atol=1e-12)
        for knee in (.4, .6, .8):
            result = output[f'knee{int(knee * 100)}']
            self.assertTrue(np.isfinite(result).all())
            self.assertLess(result[-1], ratio[-1])
            self.assertAlmostEqual(result[0], 0., places=9)
        self.assertTrue(np.any(abs(output["knee40"] - output["knee80"]) > .01))
        figures = json.loads((root / 'figures.json').read_text())['figures']
        scopes = {figure['id']: figure['scope'] for figure in figures}
        expected = {'linear-basis', 'tone-curves', 'toe-lift', 'tone-saturation', 'toning-targets',
                    'appearance-chroma', 'warp-exposure-effectiveness', 'output-rgb-compression',
                    'lut-input-grid', 'lut-interpolation'}
        self.assertEqual(set(scopes), expected)
        self.assertEqual(set(scopes.values()), {'current-reference'})
        lut_axis = np.genfromtxt(root / 'tables/lut-input-grid.dat', names=True)
        self.assertEqual(len(lut_axis), 65)
        self.assertEqual((lut_axis['y'][0], lut_axis['y'][-1]), (0., 1024.))
        interpolation = np.genfromtxt(root / 'tables/lut-interpolation.dat', names=True)
        self.assertGreater(np.max(np.abs(interpolation['shaped'] - interpolation['physical'])), 1e-3)
        np.testing.assert_allclose(interpolation['physical'][[0, -1]], [0., 1.], atol=1e-14)
        inputs = json.loads((root / 'manifest.json').read_text())['inputs']
        for name in ('lut-fit/pg013_reference.py', 'lut-fit/pg013_spec.py', 'lut-fit/f9_model.py',
                     'lut-fit/warp_kernels.py', 'lut-fit/pg013_model.py', 'blender-kernel/lut.py'):
            self.assertIn(name, inputs)

    def test_provenance_is_independent_of_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            records = []
            for name in ('first', 'different-root'):
                root = base / name
                root.mkdir()
                source = root / 'input.json'
                source.write_bytes(b'{"value": 1}\n')
                output = root / 'output'
                output.mkdir()
                (output / 'figure.png').write_bytes(b'generated bytes')
                manifest(output, [source], 'test', {'docs/data': root})
                records.append((output / 'manifest.json').read_bytes())
            self.assertEqual(*records)
            record = json.loads(records[0])
            self.assertEqual(set(record['inputs']), {'docs/data/input.json'})
            with self.assertRaisesRegex(ValueError, 'no logical provenance root'):
                manifest(output, [source], 'test', {'docs/data': base / 'unrelated'})

    def test_favicon_payloads_and_required_sources(self):
        with patch('sys.argv', ['check_favicon', '--icons', str(RESOURCES / 'icons')]):
            check_favicon.main()

    def test_movies_color_timing_and_failures(self):
        with patch('sys.argv', ['check_demos', '--spec', str(RESOURCES / 'data/demos.json')]):
            check_demos.main()

    def test_intro_output_color_timing_and_failures(self):
        with patch('sys.argv', [
            'check_intro', '--spec', str(RESOURCES / 'data/intro-video.json'),
            '--recordings', str(RESOURCES / 'intro_source'),
            '--built', str(RESOURCES / 'intro'),
        ]):
            check_intro.main()


if __name__ == '__main__':
    unittest.main()
