"""Fast float32 execution of the emitted Color equations at extreme controls.

The adapter substitutes arithmetic and texture reads, while all Color and
H-K decisions remain the actual build-only implementation under test. It is
not a product pixel evaluator or a replacement for native graph acceptance.
"""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import numpy as np

from color_tools.kernel import ColorSettings, WebSettings, prepare
from color_tools.template_build.graph import Graph
from color_tools.template_build.color_graph import ChartSockets, ColorSockets
from color_tools.template_build.guard_graph import _retained_tone_responses
from color_tools.kernel.settings import SPACES
from color_tools.perceptual_grade_reference.chart_warp import ChartWarp, Stage3BSettings
from tools.perceptual_grade.reports import full_cases, oracle


class FloatGraph(Graph):
    """Round each scalar/vector operation exactly once to binary32."""

    def __init__(self, prepared):
        super().__init__(SimpleNamespace(bl_idname="ShaderNodeTree"), prepared)

    @staticmethod
    def f(value):
        return np.asarray(value, dtype=np.float32)

    def op(self, operation, *values):
        a = tuple(self.f(value) for value in values)
        with np.errstate(all="ignore"):
            functions = {
                "ADD": lambda: a[0] + a[1],
                "SUBTRACT": lambda: a[0] - a[1],
                "MULTIPLY": lambda: a[0] * a[1],
                "MULTIPLY_ADD": lambda: a[0].astype(float) * a[1].astype(float) + a[2],
                "DIVIDE": lambda: np.divide(*np.broadcast_arrays(a[0], a[1]),
                    out=np.zeros(np.broadcast_shapes(a[0].shape, a[1].shape), np.float32),
                    where=a[1] != 0),
                "ABSOLUTE": lambda: abs(a[0]),
                "MAXIMUM": lambda: np.maximum(a[0], a[1]),
                "MINIMUM": lambda: np.minimum(a[0], a[1]),
                "SQRT": lambda: np.sqrt(np.maximum(a[0], 0.)),
                "POWER": lambda: np.power(a[0], a[1]),
                "FLOOR": lambda: np.floor(a[0]),
                "SIGN": lambda: np.sign(a[0]),
                "LESS_THAN": lambda: a[0] < a[1],
                "COMPARE": lambda: abs(a[0] - a[1]) <= a[2],
                "SINE": lambda: np.sin(a[0]),
                "COSINE": lambda: np.cos(a[0]),
                "ARCTAN2": lambda: np.arctan2(a[0], a[1]),
                "FLOORED_MODULO": lambda: np.remainder(a[0], a[1]),
                "EXPONENT": lambda: np.exp(a[0]),
                "LOGARITHM": lambda: np.log(a[0]) / np.log(a[1]),
            }
            return self.f(functions[operation]())

    def clamp(self, value, low=0., high=1.):
        return self.f(np.clip(self.f(value), self.f(low), self.f(high)))

    def select(self, condition, yes, no):
        return self.f(np.where(self.f(condition) > 0., self.f(yes), self.f(no)))

    def vector(self, values):
        return np.stack(np.broadcast_arrays(*(self.f(value) for value in values)), axis=-1)

    def split(self, value):
        return tuple(self.f(value)[..., index] for index in range(3))

    def vop(self, operation, *values):
        if operation == "SCALE":
            return self.mul(values[0], self.f(values[1])[..., None])
        return self.op(operation, *values)

    def vselect(self, condition, yes, no):
        return self.select(self.f(condition)[..., None], yes, no)

    def vselect_components(self, condition, yes, no):
        return self.select(condition, yes, no)

    def sample_field(self, table, coordinate, row, *, interpolation="Linear"):
        # Match Graph's linear reads in pixel space, including segmented rows.
        x = self.f(coordinate)
        rows = self.f(row)
        if table.segments > 1:
            segment = self.minimum(table.segments - 1, self.op("FLOOR", self.div(x, table.segment_cells)))
            x = self.sub(x, self.mul(segment, table.segment_cells))
            rows = self.madd(rows, table.segments, segment)
        x, rows = np.broadcast_arrays(x, rows)
        left = np.floor(x).astype(int)
        fraction = self.sub(x, left)
        left = np.clip(left, 0, table.pixels.shape[1] - 1)
        right = np.minimum(left + 1, table.pixels.shape[1] - 1)
        rows = np.clip(np.rint(rows).astype(int), 0, table.pixels.shape[0] - 1)
        a, b = table.pixels[rows, left], table.pixels[rows, right]
        result = self.madd(self.sub(b, a), fraction[..., None], a)
        return tuple(result[..., index] for index in range(4))

def input_state(graph, toned):
    q = np.asarray(toned.q, np.float32)
    ja = np.asarray(toned.ja, np.float32)
    c = graph.hypot(q[..., 1], q[..., 2])
    e = graph.mul(ja, abs(ja))
    magnitude = graph.hypot(ja, graph.mul(math.sqrt(66.), graph.sqrt(c)))
    return ColorSockets(graph, q[..., 0], q[..., 1], q[..., 2], e, e,
        magnitude, c, e, 0., c,
        graph._color_offset(e, magnitude, graph.mul(math.sqrt(66.), graph.sqrt(c))), ja)


class ColorTransportTests(unittest.TestCase):
    def test_tiny_chart_radii_keep_scale_ordered(self):
        controls = WebSettings(log_scale=((-8.,) * 6,) * 4)
        settings = ColorSettings(web=controls)
        prepared = prepare(color=settings, full_fields=True)
        graph = FloatGraph(prepared)
        radii = np.array((5e-32, 6e-32, 7e-32, 8e-32), dtype=np.float32)
        chart = ChartSockets(graph, np.zeros_like(radii), radii, 0., 0., radii)
        mapped = graph._chart_scale(chart)
        mapped_radii = graph.hypot(mapped.a, mapped.b)

        self.assertTrue(np.all(np.diff(mapped_radii) > 0.))
        np.testing.assert_allclose(mapped_radii, radii / 256., rtol=2e-6, atol=0.)

    def test_opposing_scale_rows_keep_chart_rays_ordered(self):
        settings = ColorSettings(web=WebSettings(
            log_scale=((8.,) * 6, (-8.,) * 6, (8.,) * 6, (-8.,) * 6)))
        graph = FloatGraph(prepare(color=settings, full_fields=True))
        radii = np.geomspace(5e-32, 1e4, 1024).astype(np.float32)
        direction = np.asarray((.6, .48, .64), dtype=np.float32)
        direction /= np.linalg.norm(direction)
        chart = radii[:, None] * direction
        mapped = graph._chart_scale(ChartSockets(
            graph, chart[:, 0], chart[:, 1], chart[:, 2], 0.))
        mapped_radii = graph.hypot(mapped.ja, graph.hypot(mapped.a, mapped.b))

        self.assertTrue(np.all(np.diff(mapped_radii) > 0.))

    def test_retained_tone_decode_requires_semantic_color_and_hk_identity(self):
        class ResponseGraph(FloatGraph):
            flags = {}

            def _color_enabled(self, name):
                return float(self.flags.get(name, False))

            def dot(self, vector, row):
                return self.f(np.sum(self.f(vector) * self.f(row), axis=-1))

        graph = ResponseGraph(prepare())
        tone = SimpleNamespace(J_A=np.array((1., 0., -1., -1.)),
            H=np.array((1., 0., -1., 1.)), achromatic=3.05, raw_a=0., raw_b=0.)
        retain, responses = _retained_tone_responses(graph, tone)
        np.testing.assert_array_equal(retain, (1., 1., 1., 0.))
        np.testing.assert_allclose(responses, (1., 1., 1.), atol=1e-7)
        # Any active authored family, including final Web Scale, requires the
        # actual Color output even if a rounded energy happens to be unchanged.
        for name in ('adaptance', 'web'):
            with self.subTest(active=name):
                graph.flags = {name: True}
                retain, _ = _retained_tone_responses(graph, tone)
                np.testing.assert_array_equal(retain, 0.)

    def test_chart_handoff_retains_signed_ja_when_half_energy_rounds_to_zero(self):
        class HalfGraph(FloatGraph):
            @staticmethod
            def f(value):
                # Compositor GPU Auto can carry these values through binary16.
                # Do not round away a representable value when the half-way
                # conversion overshoots it.
                source = np.asarray(value, dtype=np.float32)
                with np.errstate(all="ignore"):
                    rounded = source.astype(np.float16)
                    overshot = abs(rounded.astype(np.float32)) > abs(source)
                    rounded = np.where(overshot,
                        np.nextafter(rounded, np.float16(0.)), rounded)
                return rounded.astype(np.float32)

            @property
            def _color_energy_scale(self):
                return 4096.

            def _color_bounded(self, *_names, **_kwargs):
                return False

        settings = ColorSettings(web=WebSettings(
            log_scale=((1.,) * 6,) * 4))
        graph = HalfGraph(prepare(color=settings))
        ja = graph.f(522.)
        normalized = graph.div(ja, 64.)
        energy = graph.mul(normalized, normalized)
        self.assertNotEqual(energy, 0.)

        source = ColorSockets(graph, ja, 0., 100., energy, energy, ja, 100., energy,
                              chroma_value=100., ja_value=ja)
        chart = ChartSockets(graph, source.J_A, source.a, source.b, 0., 100.)
        mapped = graph._chart_scale(chart)
        self.assertNotEqual(mapped.ja, ja)
        handed = graph._chart_state(source, mapped.ja, mapped.a, mapped.b,
                                    mapped.saturated)
        self.assertEqual(handed.J_A, mapped.ja)
        self.assertNotEqual(handed.J_A, replace(handed, ja_value=None).J_A)

        tiny_ja = graph.f(.001)
        tiny_normalized = graph.div(tiny_ja, 64.)
        tiny_energy = graph.mul(tiny_normalized, tiny_normalized)
        self.assertEqual(tiny_energy, 0.)
        tiny_source = replace(source, H=tiny_ja, a=0., b=0., energy=tiny_energy,
                              reference_energy=tiny_energy, source_chroma=0.,
                              chroma_value=0., ja_value=tiny_ja)
        tiny_chart = ChartSockets(graph, tiny_source.J_A, 0., 0., 0., 0.)
        tiny_mapped = graph._chart_scale(tiny_chart)
        tiny_handoff = graph._chart_state(tiny_source, tiny_mapped.ja,
                                          tiny_mapped.a, tiny_mapped.b,
                                          tiny_mapped.saturated)
        self.assertEqual(tiny_handoff.J_A, tiny_mapped.ja)
        self.assertNotEqual(tiny_handoff.J_A,
                            replace(tiny_handoff, ja_value=None).J_A)

    def test_extreme_chart_transport_matches_reference_before_hk_repair(self):
        corpus = [row for row in full_cases.grades()
                  if row[0] in ("saturation", "all_active_saturation")]
        corpus += [row for row in full_cases.ui_boundaries()
                   if row[0] in ("all_families_max", "all_families_max_active_tail")]
        for space in SPACES:
            for name, linear, tone, color in corpus:
                with self.subTest(case=name, space=space):
                    values = full_cases.rgba(space, 256)[:, :3]
                    expected = oracle.evaluate(values, linear, tone, space)
                    prepared = prepare(linear, tone, space, color=color)
                    graph = FloatGraph(prepared)
                    state = input_state(graph, expected["tone"])
                    resolved = prepared.color.settings
                    settings = Stage3BSettings(
                        chroma_stops=resolved.web.log_chroma,
                        hue_rotation=tuple(1. if any(row) else 0.
                                           for row in resolved.web.hue_degrees),
                        scale_stops=resolved.web.log_scale,
                        adaptance=resolved.adaptance,
                        half_saturation=resolved.adaptance_half_saturation,
                    )
                    warp = ChartWarp(settings, oracle.reference_chroma(tone).tone)
                    warp.target_rings = np.asarray(prepared.color.web_parameters(
                        prepared.color.anchors)["target_angles"])
                    source = np.column_stack((state.J_A, state.a, state.b)).astype(float)
                    expected_chart = warp.apply_chart(source)
                    appearance = SimpleNamespace(
                        graph=graph, H=state.H, a=state.a, b=state.b,
                        energy=state.energy, magnitude=state.tonal_h,
                        chroma=state.chroma, J_A=state.J_A,
                    )
                    actual = graph.color(appearance)
                    actual_chart = np.column_stack((actual.J_A, actual.a, actual.b)).astype(float)
                    ab_difference = np.hypot(actual_chart[:, 1]-expected_chart[:, 1],
                                             actual_chart[:, 2]-expected_chart[:, 2])
                    ab_magnitude = np.hypot(expected_chart[:, 1], expected_chart[:, 2])
                    ab_error = ab_difference/(1.+ab_magnitude)
                    ja_error = abs(actual_chart[:, 0]-expected_chart[:, 0]) / \
                        (1.+abs(expected_chart[:, 0]))
                    normalized_error = np.maximum(ab_error, ja_error)
                    error = np.max(normalized_error, initial=0.)
                    worst = int(np.argmax(normalized_error))
                    witness = (source[worst].tolist(), actual_chart[worst].tolist(),
                               expected_chart[worst].tolist())
                    self.assertLessEqual(error, 2e-4, (name, error, witness))
                    repaired = graph.hk_guard(actual)
                    self.assertTrue(np.isfinite(repaired.q).all())
                    self.assertTrue(np.isfinite(repaired.energy).all())


if __name__ == "__main__":
    unittest.main()
