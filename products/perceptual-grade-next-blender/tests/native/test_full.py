"""Complete native Grade acceptance, independent reference and packed assets."""
import hashlib
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
import time
from unittest import mock
import unittest
import bpy
import numpy as np

from color_tools.kernel import prepare, prepare_linear, ColorSettings, LinearSettings, ToneSettings, WebSettings
from color_tools.template_build import graph as graph_module
from color_tools.template_build.graph import count_nodes, build_group, Graph, BuiltGrade
from color_tools.kernel.boundary import prepare_boundary
from tools.perceptual_grade.reports import cases, full_cases, oracle
from tools.perceptual_grade.reports.evaluate import assess
from tools.perceptual_grade.reports.full_evaluate import _corpus, _table_checks
from tools.perceptual_grade.reports.gate_policy import policy_identity
from tools.perceptual_grade.reports.native import NativeFixture
from tools.perceptual_grade.reports.color_local import stage_builder
from color_tools.perceptual_grade_reference.responses import State, signed_hk


def selected_contexts():
    context = os.environ.get('PG_FULL_CONTEXT')
    if context is None:
        return ('shader', 'compositor')
    if context not in ('shader', 'compositor'):
        raise ValueError('PG_FULL_CONTEXT must select shader or compositor')
    return (context,)


def image_receipt(image):
    return dict(size=tuple(image.size), colorspace=image.colorspace_settings.name,
                alpha_mode=image.alpha_mode, half_precision=image.use_half_precision,
                packed=bool(image.packed_file),
                pixels=hashlib.sha256(np.asarray(image.pixels[:], dtype=np.float32).tobytes()).hexdigest())


def parameter_row_group(prepared, tree_type):
    """Expose a selected Web parameter row at the constant first-height tail."""
    tree = bpy.data.node_groups.new('Parameter row isolation', tree_type)
    graph = Graph(tree, prepared)
    for name, direction, kind in (
            ('Color', 'INPUT', 'NodeSocketColor'), ('Alpha', 'INPUT', 'NodeSocketFloat'),
            ('Color', 'OUTPUT', 'NodeSocketColor'), ('Alpha', 'OUTPUT', 'NodeSocketFloat'),
            ('Decode Valid', 'OUTPUT', 'NodeSocketFloat'), ('Pole Margin', 'OUTPUT', 'NodeSocketFloat')):
        tree.interface.new_socket(name=name, in_out=direction, socket_type=kind)
    source, output = tree.nodes.new('NodeGroupInput'), tree.nodes.new('NodeGroupOutput')
    row = graph.split(source.outputs['Color'])[0]
    fields = graph.sample_field(prepared.color.web_table, 0., row)
    for value, name in ((graph.vector(fields[:3]), 'Color'), (fields[3], 'Alpha'),
                        (0., 'Decode Valid'), (0., 'Pole Margin')):
        graph.connect(value, output.inputs[name])
    return BuiltGrade(tree, tuple(graph.images), tuple(graph.helper_groups), prepared,
                      count_nodes(tree, graph.images))


class FullGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = prepare()
        cls.boundary = prepare_boundary(context.fl, context.aw, context.gamma)

    def test_local_precision_is_diagnostic_and_audit_integrity_is_reported(self):
        diagnostic = dict(scalar_precision_diagnostic_passed=False,
                          scalar_gate_required=False, audit_complete=True, finite=True)
        required = dict(scalar_precision_diagnostic_passed=True,
                        scalar_gate_required=True, audit_complete=True, finite=True)
        checks = _table_checks([diagnostic, required])
        self.assertFalse(checks['raw_scalar_precision_diagnostic_passed'])
        self.assertTrue(checks['required_scalar_precision_diagnostic_passed'])
        self.assertTrue(checks['field_diagnostics_passed'])
        for key in ('finite', 'audit_complete'):
            self.assertFalse(_table_checks([dict(diagnostic, **{key: False})])['field_diagnostics_passed'])
        self.assertFalse(_table_checks([dict(required, scalar_precision_diagnostic_passed=False)])[
            'required_scalar_precision_diagnostic_passed'])

    def test_default_full_gate_retains_exact_alternating_extremes(self):
        default = [row for row in _corpus(False) if row[0] == 'web_alternating_extremes']
        expanded = [row for row in _corpus(True) if row[0] == 'web_alternating_extremes']
        self.assertEqual(len(default), 1)
        self.assertEqual(len(expanded), 1)
        self.assertEqual(policy_identity(default[0][3]), 'web_alternating_extremes_1e-4')

    def test_parameter_rows_never_blend_unrelated_fields(self):
        prepared = prepare(color=ColorSettings(web=WebSettings(log_chroma=((16.,)*6,)*4,
                                                               log_scale=((8.,)*6,)*4)))
        rows = np.resize(np.arange(29, dtype=np.float32), 256)
        values = np.column_stack((rows, np.zeros((256, 2), np.float32), np.ones(256, np.float32)))
        expected = prepared.color.web_table.evaluate(0.)[rows.astype(int)]
        for context in selected_contexts():
            with self.subTest(context=context):
                fixture = NativeFixture(prepared, values, context, threads=2,
                                        builder=parameter_row_group)
                try:
                    actual = fixture.render()
                    np.testing.assert_array_equal(np.column_stack((actual['rgb'], actual['alpha'])), expected)
                finally:
                    fixture.close()

    def test_core_grades_all_spaces_shader_and_compositor(self):
        corpus = [row for row in full_cases.grades()
                  if row[0] in ('reset', 'all_active', 'guard_before_scale',
                                'saturation', 'all_active_saturation')]
        corpus += [row for row in full_cases.ui_boundaries()
                   if row[0] in ('all_families_max', 'all_families_max_active_tail',
                                 'web_alternating_extremes')]
        prepared_grades = {name: prepare(linear, tone, color=color, boundary=self.boundary)
                           for name, linear, tone, color in corpus}
        for space in cases.SPACES:
            values = full_cases.rgba(space, 256)
            for name, linear, tone, color in corpus:
                reference_started = time.perf_counter()
                prepared = replace(prepared_grades[name], linear=prepare_linear(linear, space), space=space)
                expected = oracle.evaluate_full(values[:, :3], linear, tone, color, space)
                reference_seconds = time.perf_counter()-reference_started
                for context in selected_contexts():
                    with self.subTest(space=space, case=name, context=context):
                        case_started = time.perf_counter()
                        fixture = NativeFixture(prepared, values, context, threads=2)
                        actual = None
                        try:
                            self.assertIs(fixture.built.prepared, prepared)
                            actual = fixture.render()
                            result = assess(actual, expected, values)
                            self.assertTrue(result['passed'], result)
                            self.assertEqual(actual['stats']['expanded_nodes'],
                                             count_nodes(fixture.built.tree).expanded_nodes)
                            for field in ('rgb', 'alpha', 'valid', 'margin', 'saturated'):
                                self.assertTrue(np.isfinite(actual[field]).all(), field)
                            np.testing.assert_array_equal(actual['alpha'], values[:, 3])
                            if context == 'compositor':
                                np.testing.assert_array_equal(actual['embedded_alpha'], values[:, 3])
                            np.testing.assert_array_equal(actual['rgb'][np.all(values[:, :3] == 0, axis=-1)], 0.)
                            if name == 'all_active':
                                self.assertGreaterEqual(len(fixture.built.images), 4)
                            if name in ('reset', 'all_active'):
                                np.testing.assert_array_equal(actual['saturated'], 0.)
                        finally:
                            disposal_started = time.perf_counter()
                            fixture.close()
                            print(json.dumps(dict(
                                kind='full_grade_case_timing', space=space,
                                case=name, context=context,
                                reference_seconds=reference_seconds,
                                initialization=fixture.initialization_timings,
                                render_seconds=None if actual is None else actual['seconds'],
                                readback_seconds=None if actual is None else actual['readback_seconds'],
                                disposal_seconds=time.perf_counter()-disposal_started,
                                total_native_seconds=time.perf_counter()-case_started,
                            )), flush=True)

    def test_chart_scale_energy_overflow_preserves_sign(self):
        linear, tone = LinearSettings(), ToneSettings()
        # Use the largest supported Stage 3B Scale control. Large finite direct
        # chart inputs make its post-Scale energy exceed float32 without asking
        # the public settings model to accept an unsupported stop value.
        color = ColorSettings(web=WebSettings(log_scale=((8.,) * 6,) * 4))
        prepared = prepare(linear, tone, color=color, boundary=self.boundary)
        ja = 1.e18
        chroma = .6 * ja
        angle = np.arange(4) * np.pi / 2
        rows = []
        for sign in (1., -1.):
            signed_ja = sign * ja
            energy = signed_ja * abs(signed_ja)
            for hue in angle:
                a, b = chroma * np.cos(hue), chroma * np.sin(hue)
                rows.append((signed_hk(signed_ja, chroma), a, b, energy))
        values = np.tile(np.asarray(rows, dtype=np.float32), (32, 1))
        source = State(values[:, :3].astype(np.float64), values[:, 3].astype(np.float64))
        expected = oracle.chart_warp(tone, color).forward_state(source)
        limit = np.finfo(np.float32).max
        self.assertTrue(np.all(np.abs(expected.energy) > limit))

        for context in selected_contexts():
            with self.subTest(context=context):
                fixture = NativeFixture(prepared, values, context, threads=2,
                    builder=partial(stage_builder, isolated=True, stage='scale'))
                try:
                    actual = fixture.render()
                    np.testing.assert_array_equal(actual['saturated'], 1.)
                    np.testing.assert_array_equal(np.sign(actual['valid']),
                                                  np.sign(expected.energy))
                    np.testing.assert_array_equal(np.abs(actual['valid']), limit)
                    np.testing.assert_allclose(actual['rgb'][:, 1:], expected.q[:, 1:],
                                              rtol=2e-5, atol=1e-4)
                    np.testing.assert_allclose(actual['alpha'], np.hypot(*expected.q[:, 1:].T),
                                              rtol=2e-5, atol=1e-4)
                finally:
                    fixture.close()

    def test_oversized_graphs_and_construction_cleanup(self):
        prepared = prepare(color=ColorSettings(web=WebSettings(hue_degrees=((1.,)*6,)*4)),
                           boundary=self.boundary)
        def resources():
            return ({item.as_pointer() for item in bpy.data.node_groups},
                    {item.as_pointer() for item in bpy.data.images})
        def oversized_count(tree, images=()):
            # Exercise the temporary admission policy without relying on a
            # particular graph remaining oversized after future optimization.
            actual = count_nodes(tree, images)
            return replace(actual, expanded_nodes=actual.expanded_nodes+1000)
        pack_image = Graph._packed_image
        def fail_after_image(graph, *args, **kwargs):
            pack_image(graph, *args, **kwargs)
            raise RuntimeError('Injected construction failure after image allocation')
        for selected in selected_contexts():
            context = {'shader': 'ShaderNodeTree', 'compositor': 'CompositorNodeTree'}[selected]
            with self.subTest(context=context, outcome='oversized_allowed'):
                baseline = resources()
                with mock.patch.object(graph_module, 'count_nodes', side_effect=oversized_count) as counted:
                    built = build_group(prepared, context)
                try:
                    counted.assert_called_once()
                    self.assertIs(built.prepared, prepared)
                    self.assertEqual(built.stats.expanded_nodes,
                                     count_nodes(built.tree).expanded_nodes+1000)
                    current = resources()
                    self.assertEqual(current[0]-baseline[0],
                        {built.tree.as_pointer(), *(tree.as_pointer() for tree in built.helper_groups)})
                    self.assertEqual(current[1]-baseline[1], {image.as_pointer() for image in built.images})
                finally:
                    built.dispose()
                self.assertEqual(resources(), baseline)
            with self.subTest(context=context, outcome='construction_failure'):
                baseline = resources()
                with mock.patch.object(Graph, '_packed_image', fail_after_image):
                    with self.assertRaisesRegex(RuntimeError, 'Injected construction failure'):
                        build_group(prepared, context)
                self.assertEqual(resources(), baseline)

    def test_packed_full_grade_reopens_without_registration(self):
        _, linear, tone, color = next(row for row in full_cases.grades() if row[0] == 'all_active')
        values = full_cases.rgba(count=256)
        prepared = prepare(linear, tone, color=color, boundary=self.boundary)
        for context in selected_contexts():
            with self.subTest(context=context):
                fixture = NativeFixture(prepared, values, context, threads=2)
                try:
                    before = fixture.render()
                    name = fixture.built.tree.name
                    resources = {image.name: image_receipt(image) for image in fixture.built.images}
                    self.assertGreaterEqual(len(resources), 4)
                    self.assertTrue(all(receipt['packed'] for receipt in resources.values()))
                    fixture.input_image.pack()
                    filename = Path(fixture.directory.name)/'complete-native-grade.blend'
                    bpy.ops.wm.save_as_mainfile(filepath=str(filename))
                    bpy.ops.wm.open_mainfile(filepath=str(filename))
                    for image_name, receipt in resources.items():
                        self.assertEqual(image_receipt(bpy.data.images[image_name]), receipt)
                    reopened = bpy.data.node_groups[name]
                    self.assertEqual(count_nodes(reopened).expanded_nodes, before['stats']['expanded_nodes'])
                    after = fixture.render()
                    for field in ('rgb', 'alpha', 'valid', 'margin', 'saturated'):
                        np.testing.assert_array_equal(after[field], before[field])
                    expected = oracle.evaluate_full(values[:, :3], linear, tone, color, 'Linear Rec.709')
                    result = assess(after, expected, values)
                    self.assertTrue(result['passed'], result)
                finally:
                    fixture.close()


if __name__ == '__main__':
    unittest.main()
