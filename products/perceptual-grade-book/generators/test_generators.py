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
        self.assertEqual(data['model'], 'perceptual-grade-reference')
        self.assertEqual(data['tone_fit_values'], [-2, 0, 1, 2])
        self.assertEqual(data['lut_size'], 65)
        self.assertEqual(data['lut_preview_size'], 33)
        self.assertEqual(data['lut_minimum'], 0.0)
        self.assertEqual(data['lut_maximum'], 1024.0)
        self.assertEqual(data['warp_exposure_effectiveness'], {
            'neutral_protection': 0.25})
        self.assertEqual(set(data['adaptance']), {'targets'})
        self.assertEqual(data['output_rgb_compression'], {
            'channel': 'red', 'peak': 1.0, 'gamut': 'ap1',
            'thresholds': [0.4, 0.6, 0.8], 'limit': 1.25,
            'roll_off': 1.2, 'hard_limit': 1.0})
        self.assertEqual(data['appearance_example'], {
            'saturation_contrast': 0.7,
            'shadow_chroma': 0.5, 'highlight_chroma': -0.35})
        # These samples catch an incorrect shadow anchor or passing normalized
        # H to the reference API, which takes appearance units.
        np.testing.assert_allclose(data['tone_targets'],
                                   [0., .19599678, .51351504, 1., 1.83748822], atol=5e-9, rtol=0)
        curves = np.genfromtxt(root / 'tables/tone-curves.dat', names=True)
        landmarks = np.genfromtxt(root / 'tables/tone-landmarks.dat', names=True)
        self.assertGreater(curves['fit3'][-1], 2.)
        self.assertGreater(landmarks['x'][-1], landmarks['y'][-1])
        tone = np.genfromtxt(root / 'tables/tone-saturation.dat', names=True)
        np.testing.assert_allclose(tone['output_saturation'], tone['input_saturation'], atol=1e-13)
        adaptance = np.genfromtxt(root / 'tables/adaptance-targets.dat', names=True)
        self.assertEqual((adaptance['a'][0], adaptance['b'][0]), (0., 0.))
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
        for threshold in (.4, .6, .8):
            width = 1. - threshold
            curve = 1. - (width / (1.25 - threshold)) ** 1.2
            excess = np.maximum(ratio - threshold, 0.) / width
            expected = threshold + np.maximum(ratio - threshold, 0.) / (
                1. + curve * excess ** 1.2) ** (1. / 1.2)
            expected = np.where(ratio <= threshold, ratio, np.minimum(expected, 1.))
            expected = np.where(ratio >= 1.25, 1., expected)
            np.testing.assert_allclose(output[f'threshold{int(threshold * 100)}'],
                                       expected, atol=1e-10)
        figures = json.loads((root / 'figures.json').read_text())['figures']
        scopes = {figure['id']: figure['scope'] for figure in figures}
        expected = {'linear-basis', 'tone-curves', 'tone-saturation', 'adaptance-targets',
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
        for name in ('reference/dctl_stages.py', 'reference/output.py', 'reference/warp6.py',
                     'reference/model.py', 'reference/responses.py',
                     'color-core/rgb_output.py', 'reference/appearance.py', 'reference/unified_chroma.py',
                     'reference/grading.py', 'blender-kernel/lut.py'):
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
