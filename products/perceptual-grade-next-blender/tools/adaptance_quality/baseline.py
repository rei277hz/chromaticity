"""Development-only native Adaptance baseline from main 18987b14619c.

Both methods below preserve that revision's arithmetic and reconstruction.
Only audit builders inherit this mixin. It is absent from extension resources.
"""

import math

from color_tools.template_build.color_graph import ChartSockets


BASELINE_REVISION = "18987b14619c"


class LegacyAdaptance:
    def _chart_adaptance_delta(self, u, v, length, k):
        magnitude = self.maximum(1., self.maximum(self.abs(u), self.maximum(self.abs(v),
                    self.maximum(length, k))))
        along, across = self.div(u, magnitude), self.div(v, magnitude)
        step, limit = self.div(length, magnitude), self.div(k, magnitude)
        limit4 = self.power(limit, 4.)
        step4 = self.power(step, 4.)
        center = self.add(limit4, self.mul(.2, step4))
        across2 = self.mul(across, across)
        along2 = self.mul(along, along)
        speed2 = self.add(along2, across2)
        constant = self.add(limit4, self.mul(speed2, speed2))
        local = self.lt(step, self.mul(.25, self.sqrt(speed2)))
        bound_rate = self.maximum(constant, 1.e-30)
        bound = self.div(self.mul(16., center), bound_rate)
        upper = self.select(local, self.minimum(2., bound), 2.)

        # Preserve the 24-round baseline's unit-interval bisection verbatim.
        span = self.mul(upper, step)
        span2 = self.mul(span, span)
        along_span = self.mul(along, span)
        half_center = self.mul(.5, center)
        target = self.select(local, self.maximum(half_center, self.mul(.0625, bound_rate)),
                             half_center)
        linear = self.mul(self.mul(2., speed2), along_span)
        quadratic = self.mul(self.madd(2., along2, self.mul(2./3., across2)), span2)
        cubic = self.mul(along_span, span2)
        quartic = self.mul(.2, self.mul(span2, span2))
        fraction = .5
        for index in range(24):
            polynomial = self.madd(fraction, quartic, cubic)
            polynomial = self.madd(fraction, polynomial, quadratic)
            polynomial = self.madd(fraction, polynomial, linear)
            polynomial = self.madd(fraction, polynomial, constant)
            below = self.lt(self.mul(fraction, polynomial), target)
            offset = 2. ** (-index - 2)
            fraction = self.add(fraction, self.select(below, offset, -offset))
        return self.mul(self.mul(upper, length), fraction)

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
        result = ChartSockets(self, ja, output_a, output_b, state.saturated)
        enabled = self.mul(active, self._color_enabled('adaptance'))
        return self._chart_route(enabled, result, state)
