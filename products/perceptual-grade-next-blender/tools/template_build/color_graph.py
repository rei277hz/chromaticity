"""Native Stage 3B chart grading and signed-energy handoff.

Parameter atlases contain authored chart controls and hue geometry.
No RGB grading samples, Python pixel evaluation, or product imports are used.
"""
from dataclasses import dataclass, replace
from functools import cached_property
import math
from numbers import Real
from typing import Optional

from ..kernel.adaptance_lookup import CELLS as ADAPTANCE_INVERSE_CELLS
from .adaptance_inverse import rho as adaptance_rho
from ..kernel.layouts import SCALE_INTEGRAL_LOOKUP_CELLS, WEB_SCALE_ROW, WEB_SEGMENT_CELLS


TAU = 2 * math.pi
SQRT_HK = math.sqrt(66.)
COLOR_NODE_COMPONENTS = (
    "web", "adaptance", "scale", "chart_state", "hk_repair", "remaining_color",
)


@dataclass(frozen=True)
class ColorSockets:
    graph: object
    H: object
    a: object
    b: object
    energy: object
    reference_energy: object
    tonal_h: object
    source_chroma: object
    source_energy: object
    saturated: object = 0.
    chroma_value: Optional[object] = None
    offset_value: Optional[object] = None
    ja_value: Optional[object] = None

    @cached_property
    def chroma(self):
        return self.chroma_value if self.chroma_value is not None else self.graph._color_norm(self.a, self.b)

    @cached_property
    def J_A(self):
        g = self.graph
        if self.ja_value is not None:
            return self.ja_value
        return g.mul(g.mul(g.sign(self.energy), g.sqrt(g.abs(self.energy))),
                     math.sqrt(g._color_energy_scale))

    @property
    def ja(self):
        return self.J_A

    @cached_property
    def q(self):
        return self.graph.vector((self.H, self.a, self.b))

    @cached_property
    def offset(self):
        """H-sqrt(66C), rationalized to retain a small signed energy."""
        g = self.graph
        if self.offset_value is not None:
            return self.offset_value
        base = g.mul(SQRT_HK, g.sqrt(self.chroma))
        magnitude = g._color_magnitude(self.energy, self.chroma)
        return g._color_offset(self.energy, magnitude, base)


@dataclass(frozen=True)
class ChartSockets:
    graph: object
    ja: object
    a: object
    b: object
    saturated: object
    chroma_value: Optional[object] = None
    delta_a: Optional[object] = None
    delta_b: Optional[object] = None

    @cached_property
    def chroma(self):
        if self.chroma_value is not None:
            return self.chroma_value
        return self.graph._color_norm(self.a, self.b)


def _active(values):
    return any(value != 0 for row in values for value in row)


class ColorGraph:
    """Mixin using Graph's cached arithmetic and caller-owned image sampling."""

    _color_full_topology = False

    def _color_node_pointers(self):
        if getattr(self, "_color_node_attribution", None) is None:
            return None
        return {node.as_pointer() for node in self.tree.nodes}

    def _record_color_nodes(self, component, before):
        attribution = getattr(self, "_color_node_attribution", None)
        if attribution is not None and before is not None:
            attribution[component].update(self._color_node_pointers() - before)

    @property
    def _color_energy_scale(self):
        return 1.0

    def _color_setting(self, name):
        return getattr(self.prepared.color.settings, name)

    def _color_enabled(self, name):
        color = self.prepared.color
        if name in ('active', 'adaptance', 'web'):
            return float(getattr(color, name if name == 'active' else name + '_active'))
        return float(_active(getattr(color.settings.web, name)))

    def _color_route(self, enabled, yes, no):
        return replace(yes, **{name: self.select(enabled, getattr(yes, name), getattr(no, name))
                              for name in ('H', 'a', 'b', 'energy', 'saturated')},
                       chroma_value=self.select(enabled, yes.chroma, no.chroma),
                       offset_value=self.select(enabled, yes.offset, no.offset),
                       ja_value=self.select(enabled, yes.J_A, no.J_A))

    def _chart_route(self, enabled, yes, no):
        def route(proposed, original):
            return original if proposed is original else self.select(enabled, proposed, original)

        return replace(yes,
                       ja=route(yes.ja, no.ja),
                       a=route(yes.a, no.a),
                       b=route(yes.b, no.b),
                       saturated=route(yes.saturated, no.saturated),
                       chroma_value=route(yes.chroma, no.chroma))

    @cached_property
    def _color_source_height(self):
        """Conservative static proof that this grade needs no overflow clamps.

        All encoded responses are bounded by 400. This bound therefore does
        not depend on the current image or sampled validation pixels. Unsafe
        bounds retain the protected graph; they never reject authored controls.
        """
        rho = sum(math.hypot(a, b) for a, b in
                  ((.0582, .1475), (.0258, .0308), (.1347, .0385), (.0289, .0096)))
        ja = 100*(1220/self.prepared.aw)**self.prepared.gamma
        c = 1204*(1+rho)/self.prepared.aw*400*math.hypot(24/11, 4/9)
        height = math.hypot(ja, math.sqrt(66*c))
        tone = self.prepared.tone
        return float(tone.remap(height)) * math.sqrt(tone.maximum_chroma_gain)

    @cached_property
    def _color_bounds(self):
        return self.prepared.color.finite_bounds(self._color_source_height)

    @property
    def _color_safe(self):
        return (self.parameters is None and not self.prepared.color.active
                and all(math.isfinite(self._color_bounds[key]) and self._color_bounds[key] < 2.**58
                        for key in ('H', 'C', 'energy', 'response', 'parameter')))

    def _color_bounded(self, *names, limit=2.**120):
        return self.parameters is None and all(math.isfinite(self._color_bounds[name]) and self._color_bounds[name] < limit
                   for name in names)

    def _color_norm(self, a, b):
        return self._color_norm_result(a, b)[0]

    def _color_norm_result(self, a, b):
        safe = self._color_bounded('C', 'pre_adaptance_C', limit=2.**58)
        value = self.sqrt(self.madd(a, a, self.mul(b, b))) if safe else self.hypot(a, b)
        return (value, 0.) if self._color_bounded('C', 'pre_adaptance_C') else self._color_positive_saturate(value)

    def _color_mul(self, a, b, bound='C'):
        return (self.mul(a, b), 0.) if self._color_bounded(bound) else self.sat_mul(a, b)

    def _color_positive_saturate(self, value):
        return self.minimum(3.4028234663852886e38, value), self.lt(3.4028234663852886e38, value)

    def _color_positive_mul(self, a, b, bound='C'):
        value = self.mul(a, b)
        return (value, 0.) if self._color_bounded(bound) else self._color_positive_saturate(value)

    def _color_flag(self, *flags):
        selected = [v for v in flags if not isinstance(v, Real) or v != 0]
        if not selected:
            return 0.
        value = selected[0]
        for other in selected[1:]:
            value = self.maximum(value, other)
        return value

    def _color_smoother(self, value):
        t = self.clamp(value)
        v = self.sub(1., t)
        # Positive Bernstein form avoids cancellation near the right endpoint;
        # sharp radial log gains amplify an otherwise small blend error.
        return self.mul(self.mul(t, self.mul(t, t)), self.madd(v, self.madd(6., v, 3.), 1.))

    def _color_height(self, table, h):
        return self.mul(table.cells, self.clamp(self.div(h, table.domain)))

    def _color_field(self, table, x, name):
        rows = {}
        result = []
        for row, channel in table.fields[name]:
            if row not in rows:
                rows[row] = self.sample_field(table, x, row)
            result.append(rows[row][channel])
        return tuple(result)

    def _color_sector(self, angle, angles):
        local = self.add(self.op('FLOORED_MODULO', self.sub(angle, angles[0]), TAU), angles[0])
        remaining = 0.
        for edge in angles[1:]:
            remaining = self.add(remaining, self.lt(local, edge))
        return local, self.sub(len(angles) - 1, remaining)

    def _chart_field(self, table, x, angle):
        knots = self._color_field(table, x, 'target_angles')
        local, index = self._color_sector(angle, knots)
        row = self.madd(2., index, table.radial_row)
        left, right, first, second = self.sample_field(table, x, row)
        return self._chart_field_blend(local, left, self.sub(right, left), first, second)

    def _chart_field_blend(self, local, left, width, first, second):
        fraction = self._color_smoother(self.div(self.sub(local, left), width))
        return self.madd(fraction, self.sub(second, first), first)

    def _chart_angular_map(self, angle, source, table, x):
        local, index = self._color_sector(angle, source)
        row = self.madd(2., index, table.angular_row)
        left_source, right_source, left_target, right_target = self.sample_field(table, x, row)
        left_edit, quadratic, cubic, _ = self.sample_field(table, x, self.add(row, 1.))
        u = self.div(self.sub(local, left_source), self.sub(right_source, left_source))
        v = self.sub(1., u)
        correction = self.madd(u, cubic, quadratic)
        correction = self.madd(u, self.madd(u, correction, left_edit), left_edit)
        chord = self.madd(u, right_target, self.mul(v, left_target))
        mapped = self.madd(self.mul(u, v), correction, chord)
        return self.sub(mapped, local)

    def _color_h(self, energy, chroma):
        base = self.mul(SQRT_HK, self.sqrt(chroma))
        magnitude = self._color_magnitude(energy, chroma)
        return self.select(self.lt(energy, 0.), self.sub(self.mul(2., base), magnitude), magnitude)

    def _color_magnitude(self, energy, chroma):
        """sqrt(|E|+66C), using a scaled E carrier for Compositor trees."""
        if self._color_energy_scale == 1.:
            absolute = self.abs(energy)
            if self._color_safe or self._color_bounded('C', 'pre_adaptance_C', limit=2.**96):
                return self.sqrt(self.madd(66., chroma, absolute))
            scale = self.maximum(absolute, chroma)
            normalized = self.madd(66., self.div(chroma, scale), self.div(absolute, scale))
            return self.mul(self.sqrt(scale), self.sqrt(normalized))
        absolute = self.mul(self.sqrt(self.abs(energy)),
                            math.sqrt(self._color_energy_scale))
        base = self.mul(SQRT_HK, self.sqrt(chroma))
        return self.hypot(absolute, base)

    def _color_offset(self, energy, magnitude, base):
        root_scale = math.sqrt(self._color_energy_scale)
        if root_scale == 1.:
            return self.div(energy, self.add(magnitude, base))
        denominator = self.add(self.div(magnitude, root_scale),
                               self.div(base, root_scale))
        return self.mul(root_scale, self.div(energy, denominator))

    def _color_radial(self, c, gain, toe):
        """Stable A and 1-A, retaining the fourth-order neutral toe."""
        scale = self.maximum(c, toe)
        cn, tn = self.div(c, scale), self.div(toe, scale)
        c2, t2 = self.mul(cn, cn), self.mul(tn, tn)
        norm = self.sqrt(self.madd(c2, c2, self.mul(t2, t2)))
        attenuation = self.div(tn, self.sqrt(norm))
        ratio = self.div(c2, norm)
        complement = self.div(self.mul(ratio, ratio),
                              self.mul(self.add(1., attenuation), self.madd(attenuation, attenuation, 1.)))
        upward = self.madd(self.sub(gain, 1.), complement, 1.)
        downward = self.madd(self.sub(1., gain), attenuation, gain)
        factor = self.select(self.lt(gain, 1.), downward, upward)
        return self._color_positive_mul(c, factor)

    def _color_anchors(self):
        return tuple(self.prepared.color.anchors)

    def _color_input(self, appearance):
        if appearance.graph is not self:
            raise ValueError('Appearance sockets belong to another Graph')
        source_energy = appearance.energy
        return ColorSockets(self, appearance.H, appearance.a, appearance.b, source_energy,
                             source_energy, appearance.magnitude, appearance.chroma, source_energy,
                             getattr(appearance, 'saturated', 0.), appearance.chroma,
                             self._color_offset(source_energy, appearance.magnitude,
                                      self.mul(SQRT_HK, self.sqrt(appearance.chroma))),
                             appearance.J_A)

    def color(self, appearance, *, guarded=False):
        before = self._color_node_pointers()
        original = self._color_input(appearance)
        self._record_color_nodes("remaining_color", before)
        prepared = self.prepared.color
        if not (self._color_full_topology or prepared.active):
            if guarded:
                before = self._color_node_pointers()
                result = self.hk_guard(original)
                self._record_color_nodes("hk_repair", before)
                return result
            return original
        state = ChartSockets(self, original.J_A, original.a, original.b,
                             original.saturated, original.chroma)
        before = self._color_node_pointers()
        state = self._chart_web(state)
        self._record_color_nodes("web", before)
        before = self._color_node_pointers()
        state = self._chart_adaptance(state)
        self._record_color_nodes("adaptance", before)
        before = self._color_node_pointers()
        state = self._chart_scale(state)
        self._record_color_nodes("scale", before)
        before = self._color_node_pointers()
        state = self._chart_state(original, state.ja, state.a, state.b, state.saturated)
        self._record_color_nodes("chart_state", before)
        before = self._color_node_pointers()
        state = self._color_route(self._color_enabled('active'), state, original)
        self._record_color_nodes("remaining_color", before)
        if guarded:
            before = self._color_node_pointers()
            state = self.hk_guard(state)
            self._record_color_nodes("hk_repair", before)
        return state

    def color_and_guard(self, appearance):
        """Apply the chart-space Stage 3B map before the H-K export repair."""
        return self.color(appearance, guarded=True)

    def _chart_state(self, previous, ja, a, b, saturated=0.):
        normalized_ja = self.div(ja, math.sqrt(self._color_energy_scale))
        energy, energy_flag = self._color_mul(normalized_ja, self.abs(normalized_ja), 'energy')
        chroma = self.hypot(a, b)
        height = self._color_h(energy, chroma)
        return replace(previous, H=height, a=a, b=b, energy=energy,
                       chroma_value=chroma, offset_value=None, ja_value=ja,
                       saturated=self._color_flag(previous.saturated, saturated, energy_flag))

    def _chart_web(self, state):
        prepared = self.prepared.color
        if not (self._color_full_topology or self._color_enabled('web')):
            return state
        table = prepared.web_table
        ja = state.ja
        height = self.abs(ja)
        x = self._color_height(table, height)
        original_angle = self.op('ARCTAN2', state.b, state.a)
        if self.parameters is None:
            source = self._color_field(table, x, 'angles')
            hue_delta = self._chart_angular_map(original_angle, source, table, x)
        else:
            hue_delta = self._chart_web_value(table, x, original_angle, 0)
        hue_enabled = self._color_enabled('hue_degrees')
        toe_values = self.sample_field(prepared.web_toe_table,
            self._color_height(prepared.web_toe_table, height), 0)
        toe = toe_values[0]
        chroma = state.chroma
        hue_fade = self._color_smoother(self.div(chroma, toe))
        angle = self.madd(hue_fade, hue_delta, original_angle)
        angle = self.select(hue_enabled, angle, original_angle)
        if self.parameters is None:
            stops = self._chart_field(table, x, angle)
        else:
            stops = self._chart_web_value(table, x, angle, 1)
        gain = self.power(2., stops)
        changed, flag = self._color_radial(chroma, gain, toe)
        enabled = self._color_enabled('log_chroma')
        output_chroma = self.select(enabled, changed, chroma)
        output_a = self.mul(output_chroma, self.op('COSINE', angle))
        output_b = self.mul(output_chroma, self.op('SINE', angle))
        unchanged = self.op('COMPARE', angle, original_angle, 0.)
        radial = self.select(self.lt(0., chroma), self.div(output_chroma, chroma), 1.)
        output_a = self.select(unchanged, self.mul(state.a, radial), output_a)
        output_b = self.select(unchanged, self.mul(state.b, radial), output_b)
        result = ChartSockets(self, ja, output_a, output_b,
                              self._color_flag(state.saturated,
                                  self.select(enabled, flag, 0.)), output_chroma)
        return self._chart_route(self._color_enabled('web'), result, state)

    def _chart_adaptance_delta(self, u, v, length, k):
        magnitude = self.maximum(1., self.maximum(self.abs(u), self.maximum(self.abs(v),
                    self.maximum(length, k))))
        along, across = self.div(u, magnitude), self.div(v, magnitude)
        step, limit = self.div(length, magnitude), self.div(k, magnitude)
        limit2, step2 = self.mul(limit, limit), self.mul(step, step)
        limit4, step4 = self.mul(limit2, limit2), self.mul(step2, step2)
        center = self.add(limit4, self.mul(.2, step4))
        across2 = self.mul(across, across)
        along2 = self.mul(along, along)
        coefficient = self.add(limit4, self.mul(across2, across2))
        cubic = self.mul(2./3., across2)
        primitive = self.mul(along, self.madd(along2,
            self.madd(.2, along2, cubic), coefficient))
        wanted = self.madd(step, center, primitive)

        # G(z)=coefficient*z+cubic*z^3+z^5/5 is monotone. Normalize
        # its inverse onto b in [0,2/3], p in [0,1] before the direct fit.
        radius = self.power(self.mul(5., self.abs(wanted)), .2)
        radius2 = self.mul(radius, radius)
        coefficient2 = self.sqrt(coefficient)
        b = self.clamp(self.div(cubic, self.maximum(coefficient2, 1.e-30)), 0., 2./3.)
        p = self.div(radius2, self.maximum(
            self.madd(math.sqrt(5.), coefficient2, radius2), 1.e-30))
        radius4 = self.mul(radius2, radius2)
        q = self.div(radius4, self.maximum(
            self.madd(5., coefficient, radius4), 1.e-30))
        inverse = self.mul(self.mul(self.sign(wanted), radius),
                           self.mul(q, self._chart_adaptance_rho(b, p)))

        # Rationalize z-u through the positive divided difference of G.
        # This preserves tiny positive travel beside large source chroma.
        middle = self.mul(.5, self.add(inverse, along))
        half_delta = self.mul(.5, self.sub(inverse, along))
        middle2 = self.mul(middle, middle)
        half_delta2 = self.mul(half_delta, half_delta)
        joint = self.add(across2, middle2)
        secant = self.add(limit4, self.madd(half_delta2,
            self.madd(.2, half_delta2, self.madd(2., middle2, cubic)),
            self.mul(joint, joint)))
        multiplier = self.minimum(2., self.div(center, self.maximum(secant, 1.e-30)))
        return self.mul(length, multiplier)

    def _chart_adaptance_rho(self, b, p):
        return adaptance_rho(self, b, p)

    def _chart_adaptance(self, state):
        prepared = self.prepared.color
        if not (self._color_full_topology or self._color_enabled('adaptance')):
            return state
        ja = state.ja
        height = self.abs(ja)
        table = prepared.adaptance_table
        s = self.mul(math.sqrt(self.prepared.aw/(3.05*400.)),
                     self.power(self.mul(.01, height), 1./(2*self.prepared.gamma)))
        coordinate = self.div(s, self.add(1., s))
        targets = self.sample_field(table, self.mul(table.cells, coordinate), 0)
        da, db = targets[0], targets[1]
        target_length = self.hypot(da, db)
        direction_a = self.div(da, target_length)
        direction_b = self.div(db, target_length)
        active = self.mul(self.lt(0., target_length), self.lt(0., height))
        half = self._color_setting('adaptance_half_saturation')
        k = self.mul(half, height)
        u = self.madd(state.a, direction_a, self.mul(state.b, direction_b))
        v = self.sub(self.mul(state.b, direction_a), self.mul(state.a, direction_b))
        delta = self._chart_adaptance_delta(u, v, target_length, k)
        output_a = self.madd(delta, direction_a, state.a)
        output_b = self.madd(delta, direction_b, state.b)
        off_neutral = self.lt(0., self.maximum(self.abs(state.a), self.abs(state.b)))
        off_negative_target = self.lt(0., self.maximum(self.abs(self.add(state.a, da)),
                                                       self.abs(self.add(state.b, db))))
        output_a = self.mul(off_negative_target, self.select(off_neutral, output_a, da))
        output_b = self.mul(off_negative_target, self.select(off_neutral, output_b, db))
        enabled = self.mul(active, self._color_enabled('adaptance'))
        movement_a = self.mul(delta, direction_a)
        movement_b = self.mul(delta, direction_b)
        movement_a = self.select(off_neutral, movement_a, da)
        movement_b = self.select(off_neutral, movement_b, db)
        movement_a = self.select(off_negative_target, movement_a, self.mul(-1., state.a))
        movement_b = self.select(off_negative_target, movement_b, self.mul(-1., state.b))
        movement_a = self.mul(enabled, movement_a)
        movement_b = self.mul(enabled, movement_b)
        if hasattr(self, 'adaptance_delta'):
            self.adaptance_delta = movement_a, movement_b
        result = ChartSockets(self, ja, output_a, output_b, state.saturated,
                              delta_a=movement_a, delta_b=movement_b)
        return self._chart_route(enabled, result, state)

    def _chart_stretch_integral(self, value, knots, slopes):
        # The slope holds its Shadows value from zero to the first anchor.
        result = self.mul(self.minimum(value, knots[1]), slopes[0])
        for index in range(1, 4):
            width = self.sub(knots[index+1], knots[index])
            safe_width = self.maximum(width, 1.e-30)
            u = self.clamp(self.div(self.sub(value, knots[index]), safe_width))
            u2 = self.mul(u, u)
            area = self.mul(self.mul(u2, u), self.sub(1., self.mul(.5, u)))
            segment = self.madd(slopes[index], self.sub(u, area),
                                self.mul(slopes[index+1], area))
            result = self.madd(width, segment, result)
        return self.madd(self.maximum(self.sub(value, knots[-1]), 0.), slopes[-1], result)

    def _chart_scale_integral_weights(self, radius, chroma_fraction, anchors):
        """Bilinearly sample the four normalized Scale integral weights."""
        table = self.prepared.color.adaptance_table
        if table is None:
            raise ValueError('Stage 3 Scale lookup requires the Adaptance parameter role')
        cells = SCALE_INTEGRAL_LOOKUP_CELLS
        start_row = table.semantic_rows * table.segments
        fraction = self.clamp(chroma_fraction)
        x = self.mul(self.sub(1., self.sqrt(self.sub(1., fraction))), float(cells))
        radius_root = self.div(self.sqrt(radius), self.sqrt(anchors[-1]))
        radius_fraction = self.div(radius_root, self.add(1., radius_root))
        y = self.mul(self.clamp(radius_fraction), float(cells))
        return self.parameters.sample_rect_field('adaptance', x, y, start_row, cells)

    def _chart_scale(self, state):
        prepared = self.prepared.color
        if not (self._color_full_topology or self._color_enabled('log_scale')):
            return state
        table = prepared.web_table
        ja, a, b = state.ja, state.a, state.b
        chroma = state.chroma
        radius, radius_flag = self._color_positive_saturate(self.hypot(ja, chroma))
        lightness = self.div(self.abs(ja), radius)
        chroma_fraction = self.div(chroma, radius)
        fade_t = self.minimum(1., self.mul(10., chroma_fraction))
        fade = self.mul(self.mul(fade_t, fade_t), self.sub(3., self.mul(2., fade_t)))
        angle = self.op('ARCTAN2', b, a)
        anchors = self._color_anchors()
        row = WEB_SCALE_ROW * table.segments
        position = self.mul(
            self.op('FLOORED_MODULO', angle, TAU), WEB_SEGMENT_CELLS / TAU,
        )
        low = self.op('FLOOR', position)
        high = self.minimum(table.cells, self.add(low, 1.))
        fraction = self.sub(position, low)
        low_values = self.sample_field(table, low, row, interpolation='Closest')
        high_values = self.sample_field(table, high, row, interpolation='Closest')
        stops = tuple(self.madd(fraction, self.sub(high_value, low_value), low_value)
                      for low_value, high_value in zip(low_values, high_values))
        slopes = [self.power(2., self.mul(fade, stop)) for stop in stops[:len(anchors)]]
        if self.parameters is None:
            knots = [0.]
            for anchor in anchors:
                denominator = self.add(self.hypot(self.mul(66., chroma_fraction),
                                                   self.mul(self.mul(2., anchor), lightness)),
                                       self.mul(66., chroma_fraction))
                knots.append(self.div(self.mul(2., self.mul(anchor, anchor)),
                                      self.maximum(denominator, 1.e-30)))
            mapped = self._chart_stretch_integral(radius, tuple(knots),
                                                  (slopes[0], *slopes))
        else:
            weights = self._chart_scale_integral_weights(radius, chroma_fraction, anchors)
            gain = self.madd(weights[0], self.sub(slopes[0], slopes[3]),
                    self.madd(weights[1], self.sub(slopes[1], slopes[3]),
                    self.madd(weights[2], self.sub(slopes[2], slopes[3]), slopes[3])))
            mapped = self.mul(radius, gain)
        mapped, flag = self._color_positive_saturate(mapped)
        # The integrated sum can round even when every slope is one.
        gain = self.select(self.lt(0., chroma), self.div(mapped, radius), 1.)
        output = self.vscale(self.vector((ja, a, b)), gain)
        output, vector_flag = self.vsaturate(output)
        out_ja, out_a, out_b = self.split(output)
        result = ChartSockets(self, out_ja, out_a, out_b,
                              self._color_flag(state.saturated, radius_flag, flag, vector_flag))
        return self._chart_route(self._color_enabled('log_scale'), result, state)
