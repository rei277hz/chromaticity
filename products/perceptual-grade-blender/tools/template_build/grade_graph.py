"""Native PG 0.1 Grade graphs driven by two parameter banks."""

import math

from ..kernel import pg01_spec as spec
from ..kernel.prepare import _REGION_KNEE, _REGION_OFFSET, _REGION_PEAK, _REGION_SLOPE
from ..kernel.settings import SATURATION_AXIS_SCALE
from .graph import Graph, AppearanceSockets, BuiltGrade, TREE_TYPES, count_nodes, _prune_unused
from .compositor_output import finite_color
from .output_graph import add_output_inputs, apply_output
from ..kernel.grade_parameters import (
    MATRIX_RED_SLOT, MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT,
    TONE_SCALARS_SLOT, TONE_DOMAIN_SLOT, GRADE_FLAGS_SLOT, OUTPUT_MATRIX_ROW_SLOTS,
    TONING_ORIGIN_SLOT, TONE_BOUNDS_SLOTS, TONE_SEGMENT_SLOTS,
    APPEARANCE_SCALARS_SLOT,
    WARP_APPEARANCE_SLOT, WARP_ANCHOR_SLOTS, WARP_SEGMENT_SLOTS, WARP_DENSITY_SLOTS, WARP_EXPOSURE_SLOTS,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_SCHEMA, PARAMETER_SHAPE, parameter_content_signature,
    parameter_image_matches, prepare_parameters, parameter_bank_images,
    bind_parameter_bank, PARAMETER_ROLES,
)
from ..kernel.grade_bindings import (
    PARAMETER_IMAGE, PARAMETER_BANK_BINDINGS, PARAMETER_BINDING,
    PARAMETER_ACTIVE_BANK, PARAMETER_GENERATION, PARAMETER_SELECTOR,
    PARAMETER_SAMPLE_SELECTOR, PARAMETER_SAMPLE_ID, PARAMETER_SAMPLE_KIND,
    PARAMETER_READER, PARAMETER_READER_BANK,
    PARAMETER_READER_ROLE, PARAMETER_SAMPLE_ROLE, PARAMETER_ROLE,
)


class ParameterGraph(Graph):
    """Evaluate the PG 0.1 stages using sampled Grade parameters."""

    def _state(self, ja, a, b):
        return AppearanceSockets(self, ja, a, b, self.hypot(a, b))

    def _parameter_lanes(self, slot):
        color, alpha = self.parameters.sample(slot)
        return (*self.split(color), alpha)

    def _square(self, x):
        return self.mul(x, x)

    def _lerp(self, a, b, t):
        return self.madd(t, self.sub(b, a), a)

    def _scale(self, state, gain):
        return AppearanceSockets(self, self.mul(state.J_A, gain), self.mul(state.a, gain),
                                 self.mul(state.b, gain), self.mul(state.chroma, gain))

    def _radial(self, state, gain):
        return AppearanceSockets(self, state.J_A, self.mul(state.a, gain), self.mul(state.b, gain),
                                 self.mul(state.chroma, gain))

    def _ray_gain(self, ja, chroma, target):
        half = self.mul(.5 * spec.HK, self.div(chroma, target))
        return self.div(target, self.add(self.hypot(ja, half), half))

    def _rational(self, t, rate, left, right):
        u = self.sub(1., t)
        denominator = self.madd(rate, self.add(self._square(t), self._square(u)),
                                self.mul(self.add(left, right), self.mul(t, u)))
        numerator = self.mul(t, self.madd(rate, t, self.mul(left, u)))
        return self.div(numerator, denominator)

    def _inverse_rational(self, y, rate, left, right):
        y = self.clamp(y)
        v = self.sub(1., y)
        b = self.sub(self.mul(left, v), self.mul(right, y))
        root = self.sqrt(self.madd(self.mul(4., self._square(rate)), self.mul(y, v), self._square(b)))
        negative = self.lt(b, 0.)
        twice = self.mul(2., rate)
        numerator = self.select(negative, self.sub(root, b), self.mul(twice, y))
        other = self.select(negative, self.mul(twice, v), self.add(root, b))
        return self.div(numerator, self.add(numerator, other))

    def _hue_angle(self, state, direction=None):
        a, b = (state.a, state.b) if direction is None else direction
        return self.op('ARCTAN2', b, self.select(self.lt(0., state.chroma), a, 1.))

    def _hue_sector(self, state, count, direction=None):
        # Source hue and final exposure both have uniformly spaced knots.
        relative = self.madd(self._hue_angle(state, direction), count / math.tau, -spec.HUE_ANGLES[0] * count / 360.)
        position = self.op('FLOORED_MODULO', relative, float(count))
        i = self.minimum(float(count - 1), self.op('FLOOR', position))
        return i, self.sub(position, i)

    def _warp_inverse(self, state):
        hue = self.div(self._hue_angle(state), math.radians(1.))
        records = [self._parameter_lanes(s) for s in WARP_ANCHOR_SLOTS[::3]]
        relative = self.sub(hue, spec.HUE_ANGLES[0])
        x = self.op('FLOORED_MODULO', self.sub(relative, records[0][0]), 360.)
        i, origin, edge = 0., 0., records[0][1]
        for index, (_, gap, _, _) in enumerate(records[1:], 1):
            before = self.lt(x, edge)
            i = self.select(before, i, float(index))
            origin = self.select(before, origin, edge)
            edge = self.add(edge, gap)

        def record(offset):
            return self.split(self.parameters.indexed(WARP_ANCHOR_SLOTS[offset], i, stride=3)[0])

        _, gap, split = record(0)
        low, mid, high = record(1)
        t = self.clamp(self.div(self.sub(x, origin), gap))
        lower = self.lt(t, split)
        upper = self.sub(1., lower)
        width = self.select(lower, split, self.sub(1., split))
        start = self.mul(upper, split)
        rate = self.mul(1./30., self.mul(gap, width))
        left, right = self.select(lower, low, mid), self.select(lower, mid, high)
        x = self._inverse_rational(self.div(self.sub(t, start), width), rate, left, right)
        t = self.mul(.5, self.add(upper, x))
        angle = self.sub(self.madd(60., self.add(i, t), spec.HUE_ANGLES[0]), hue)
        left, middle, right = record(2)
        gain = self._lerp(self.select(lower, left, middle), self.select(lower, middle, right), x)
        return self.mul(math.radians(1.), angle), self.div(1., gain)

    def _warp_forward(self, state):
        i, t = self._hue_sector(state, 12)
        coeff, curvature = self.parameters.indexed(WARP_SEGMENT_SLOTS[0], i)
        offset, width, left = self.split(coeff)
        u = self.sub(1., t)
        # Divide the rational quadratic by its positive segment secant.
        # The resulting denominator is >= 1 - 2 t (1 - t) >= 1/2.
        y = self.div(self.mul(t, self.madd(left, u, t)), self.madd(curvature, self.mul(t, u), 1.))
        angle = self.madd(-math.pi / 6., t, self.madd(width, y, offset))
        start, delta, _ = self.split(self.parameters.indexed(WARP_DENSITY_SLOTS[0], i)[0])
        return angle, self.madd(delta, t, start)

    def warp6(self, state, *, inverse=False, defer_density=False):
        """Map hue with two exact monotone segments per sector, then apply density."""
        angle, gain = self._warp_inverse(state) if inverse else self._warp_forward(state)
        _, rotates, _, scales = self._parameter_lanes(GRADE_FLAGS_SLOT)
        radians = self.select(rotates, angle, 0.)
        c, s = self.op('COSINE', radians), self.op('SINE', radians)
        a = self.sub(self.mul(c, state.a), self.mul(s, state.b))
        b = self.madd(s, state.a, self.mul(c, state.b))
        rotated = AppearanceSockets(self, state.J_A, a, b, state.chroma)
        if defer_density:
            return rotated, gain
        radial = self._radial(rotated, gain)
        moved = self._scale(radial, self._ray_gain(radial.J_A, radial.chroma, state.magnitude))
        return AppearanceSockets(self, *(self.select(scales, getattr(moved, key), getattr(rotated, key))
                                         for key in ('J_A', 'a', 'b', 'chroma')))

    def expose(self, state, *, inverse=False, direction=None):
        """Interpolate stops on the final hue, with rational neutral protection."""
        sector, t = self._hue_sector(state, 6, direction)
        left, delta, _ = self.split(self.parameters.indexed(WARP_EXPOSURE_SLOTS[0], sector)[0])
        ev = self.madd(delta, t, left)
        protective = self.mul(self._parameter_lanes(WARP_APPEARANCE_SLOT)[0], state.J_A)
        scale = self.maximum(self.abs(protective), state.chroma)
        c2 = self._square(self.div(state.chroma, scale))
        weight = self.div(c2, self.add(c2, self._square(self.div(protective, scale))))
        gain = self.power(2., self.mul(weight, self.mul(-1., ev) if inverse else ev))
        if direction is None:
            return self._scale(state, gain)
        radius = self.mul(state.chroma, gain)
        return AppearanceSockets(self, self.mul(state.J_A, gain), self.mul(direction[0], radius),
                                 self.mul(direction[1], radius), radius)

    def _interval(self, value, boundaries):
        # Count the knots above the sample. This also selects the upper
        # interval at a knot, including the final extrapolation segment.
        index = float(len(boundaries))
        for edge in boundaries:
            index = self.sub(index, self.lt(value, edge))
        return index

    def _tone_curve(self, h, inverse):
        knots = ((*spec.TONE_J[:2], 100., spec.TONE_J[2]) if inverse else
                 self._parameter_lanes(TONE_DOMAIN_SLOT))
        i = self._interval(h, knots[:-1])
        coeff, _ = self.parameters.indexed(TONE_SEGMENT_SLOTS[0], i)
        d, left, right = self.split(coeff)
        bounds, dy = self.parameters.indexed(TONE_BOUNDS_SLOTS[0], i)
        x0, y0, dx = self.split(bounds)
        t = self.clamp(self.div(self.sub(h, y0 if inverse else x0), dy if inverse else dx))
        tail = self.lt(knots[-1], h)
        if inverse:
            t = self._inverse_rational(t, d, left, right)
            return self.select(tail, self.add(x0, self.div(self.sub(h, y0), d)), self.madd(t, dx, x0))
        value = self._rational(t, d, left, right)
        return self.select(tail, self.madd(self.sub(h, x0), d, y0), self.madd(value, dy, y0))

    def tone(self, state, *, inverse=False, density=None):
        target = self._tone_curve(state.magnitude, inverse)
        active, _, _, scales = self._parameter_lanes(GRADE_FLAGS_SLOT)
        gain = 1. if density is None else density
        if density is not None:
            # Both Warp Density and Tone preserve the signed ray after the
            # density adjustment. A single normalization suffices for both.
            target = self.select(active, target, state.magnitude)
            active = self.maximum(active, scales)
        ray = self._ray_gain(state.J_A, self.mul(gain, state.chroma), target)
        radial = self.select(active, self.mul(gain, ray), 1.)
        return AppearanceSockets(self, self.select(active, self.mul(state.J_A, ray), state.J_A),
                                 self.mul(state.a, radial), self.mul(state.b, radial),
                                 self.mul(state.chroma, radial))

    def black(self, state, *, inverse=False):
        lift = self._parameter_lanes(TONE_SCALARS_SLOT)[0]
        endpoint = spec.BLACK_ENDPOINT
        b = self.div(lift, endpoint)
        k = self.sub(2., b)
        j = state.J_A
        t = self.clamp(self.div(j, endpoint), -1., 1.)
        if inverse:
            delta = self.sub(b, t)
            a = self.mul(b, self.add(2., k))
            d = self.mul(b, self.madd(2., k, 3.))
            c = self.sub(1., self.mul(b, k))
            m = self.div(self.madd(2., k, 3.), self.mul(3., self.add(2., k)))
            h = self.madd(d, m, c)
            def factor(x):
                return self.madd(x, self.sub(d, self.mul(a, x)), c)
            v = self.div(self.sub(self.maximum(delta, 0.), self.mul(m, factor(m))), h)
            arg = self.mul(1.5, self.mul(self.sqrt(self.div(self.mul(3., a), h)), v))
            w = self.mul(2., self.op('SINE', self.div(self.op('ARCSINE', self.clamp(arg, -1., 1.)), 3.)))
            x = self.add(m, self.div(v, self.sub(1., self.div(self._square(w), 3.))))
            negative = self.div(self.mul(-endpoint, delta), factor(x))
            positive = self.div(self.sub(j, lift), self.madd(b, self.maximum(self.sub(t, b), 0.),
                                                          self._square(self.sub(1., b))))
            value = self.select(self.lt(0., delta), negative, positive)
            ja = self.select(self.lt(self.abs(j), endpoint), value, j)
        else:
            # Both branches taper by (1 - |t|)², which vanishes exactly
            # beyond either endpoint because t has already been clamped.
            taper = self._square(self.sub(1., self.abs(t)))
            negative = self.sub(1., self.mul(self.add(2., k), t))
            positive = self.div(1., self.sub(1., self.mul(b, t)))
            delta = self.mul(taper, self.select(self.lt(t, 0.), negative, positive))
            ja = self.madd(lift, delta, j)
        return AppearanceSockets(self, ja, state.a, state.b, state.chroma)

    def toning(self, state, *, inverse=False):
        return self.toning_with_direction(state, inverse=inverse)[0]

    def toning_with_direction(self, state, *, inverse=False):
        height = self.abs(state.J_A)
        knots = spec.TONING_J
        i = self._interval(height, knots[:-1])
        left, inverse_width = self.parameters.indexed(TONING_ORIGIN_SLOT, i)
        right, _ = self.parameters.indexed(TONING_ORIGIN_SLOT + 1, i)
        u = self.mul(self.sub(height, self.split(left)[2]), inverse_width)
        # Smooth only the first interval. The last one continues past white.
        smooth = self.clamp(u)
        smooth = self.mul(self._square(smooth), self.madd(-2., smooth, 3.))
        t = self.select(self.lt(i, .5), smooth, u)
        da, db = (self._lerp(x, y, t) for x, y in zip(self.split(left)[:2], self.split(right)[:2]))
        # Warp and Tone propagate their chroma. Avoid recovering it a
        # second time when converting the current opponents to raw units.
        # Safe division gives a zero pair at the neutral origin.
        norm = state.chroma
        old = self.mul(1204./spec.AW, self._hue_eccentricity(
            self.div(state.a, norm), self.div(state.b, norm),
        ))
        op = self.sub if inverse else self.add
        u, v = op(self.div(state.a, old), da), op(self.div(state.b, old), db)
        c, s, radius = self._direction_radius(u, v)
        gain = self.mul(1204./spec.AW, self._hue_eccentricity(c, s))
        result = AppearanceSockets(self, state.J_A, self.mul(u, gain), self.mul(v, gain),
                                   self.mul(radius, gain))
        return result, (c, s), gain

    def _saturation_gain(self, ja, chroma, inverse):
        contrast, gain, pivot, _ = self._parameter_lanes(APPEARANCE_SCALARS_SLOT)
        if inverse:
            contrast, gain = self.div(1., contrast), self.div(1., gain)
            chroma = self.mul(chroma, gain)
        knee = self.mul(self.abs(ja), pivot)
        ratio = self.div(self.minimum(chroma, knee), self.maximum(chroma, knee))
        blend = self.madd(contrast, self.sub(1., ratio), ratio)
        total = self.select(self.lt(chroma, knee), self.div(1., blend), blend)
        return self.mul(total, gain)

    def saturate(self, state, *, inverse=False):
        return self._radial(state, self._saturation_gain(state.J_A, state.chroma, inverse))

    def _regional_control(self, h):
        """Fade the active slider over the two sides of its integrated smoothstep."""
        x = self.minimum(self.mul(.01, h), _REGION_PEAK)
        delta = self.sub(x, 1.)
        arc = self.sqrt(self.madd(delta, delta, .15**2))
        shoulder = self.madd(.5, self.add(delta, arc), -_REGION_OFFSET)
        v = self.madd(_REGION_SLOPE, self.madd(-_REGION_KNEE, x, shoulder), self.mul(.8, x))
        low, left, center, right, high = spec.SATURATION
        shadow = self.lt(v, center)
        end = self.select(shadow, low, high)
        bend = self.select(shadow, left, right)
        outer = self.select(shadow, self.lt(v, left), self.lt(right, v))
        origin = self.select(outer, end, center)
        width = self.sub(bend, origin)
        t = self.clamp(self.div(self.sub(v, origin), width))
        fraction = self.abs(self.div(width, self.sub(end, center)))
        area = self.mul(fraction, self.mul(self._square(t), self.mul(t, self.sub(2., t))))
        fade = self.select(outer, self.sub(1., area), area)
        _, low_control, high_control, _ = self._parameter_lanes(WARP_APPEARANCE_SLOT)
        control = self.select(shadow, low_control, high_control)
        return control, self.mul(fade, control)

    def _regional_gain(self, saturation, control, faded, inverse):
        """Solve the inverse in positive odds, keeping the gain finite at both rims."""
        a, b = self.madd(-.5, control, 1.), self.madd(.5, control, 1.)
        af, bf = self.add(a, faded), self.sub(b, faded)
        u = v = saturation
        if inverse:
            complement = self.sub(1., v)
            left, right = self.mul(a, v), self.mul(b, complement)
            k = self.sub(self.mul(af, complement), self.mul(bf, v))
            root = self.sqrt(self.madd(self.mul(4., left), right, self._square(k)))
            negative = self.lt(k, 0.)
            numerator = self.select(negative, self.sub(root, k), self.mul(2., left))
            other = self.select(negative, self.mul(2., right), self.add(root, k))
            u = self.div(numerator, self.add(numerator, other))
        complement = self.sub(1., u)
        denom = self.madd(a, complement, self.mul(b, u))
        scale = self.madd(af, complement, self.mul(b, u))
        rest = self.madd(a, complement, self.mul(bf, u))
        if not inverse:
            v = self.div(self.mul(u, scale), denom)
        product = self.mul(self.mul(denom, rest), self.add(1., v))
        gain = self.mul(scale, self.sqrt(self.div(self.add(1., u), product)))
        return self.div(1., gain) if inverse else gain

    def regional(self, state, *, inverse=False):
        """Edit globally adjusted saturation, then restore H–K brightness."""
        h, ja, chroma = state.magnitude, state.J_A, state.chroma
        control, faded = self._regional_control(h)
        initial = self._saturation_gain(ja, chroma, False)
        adjusted = self.mul(chroma, initial)
        sat = self.div(adjusted, self.hypot(adjusted, self.mul(SATURATION_AXIS_SCALE, ja)))
        gain = self.mul(initial, self._regional_gain(sat, control, faded, inverse))
        gain = self.mul(gain, self._saturation_gain(ja, self.mul(chroma, gain), True))
        active = self.mul(self.abs(self.sign(faded)), self.mul(self.abs(self.sign(ja)), self.lt(0., chroma)))
        ray = self._ray_gain(ja, self.mul(chroma, gain), h)
        radial = self.select(active, self.mul(gain, ray), 1.)
        return AppearanceSockets(self, self.select(active, self.mul(ja, ray), ja),
                                 self.mul(state.a, radial), self.mul(state.b, radial),
                                 self.mul(chroma, radial))


class ParameterBindings:
    """Sample immutable banks with fixed slots or bounded integer offsets."""

    def __init__(self, graph, parameters, images=None, *, active_bank=0):
        self.graph = graph
        if active_bank not in (0, 1):
            raise ValueError("Grade active bank must be 0 or 1")
        if images is None:
            banks = []
            for bank in (0, 1):
                bundle = {}
                for role, pixels in parameters.roles.items():
                    image = graph._packed_image(
                        pixels, key=('grade_parameters', bank, role),
                        label=f'Perceptual Grade {role} bank {bank}',
                    )
                    image[PARAMETER_IMAGE] = PARAMETER_SCHEMA
                    image[PARAMETER_ROLE] = role
                    image[PARAMETER_CONTENT_SIGNATURE] = parameter_content_signature(pixels)
                    bundle[role] = image
                banks.append(bind_parameter_bank(bundle))
            images = tuple(banks)
        else:
            images = tuple(images)
            if len(images) != 2 or images[0] == images[1]:
                raise ValueError("Grade requires two distinct parameter images")
            for image in images:
                if (image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                        or tuple(image.size) != (PARAMETER_SHAPE[1], PARAMETER_SHAPE[0])):
                    raise ValueError("Invalid shared Grade parameter image")
                for role_image in parameter_bank_images(image).values():
                    if role_image is not None and role_image not in graph.images:
                        graph.images.append(role_image)
        if len(images) != 2:
            raise ValueError("Grade requires exactly two parameter banks")
        for image in images:
            if (image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                    or tuple(image.size) != (PARAMETER_SHAPE[1], PARAMETER_SHAPE[0])
                    or not parameter_image_matches(image)):
                raise ValueError("Invalid Grade parameter bank")
        self.images = images
        self.bundles = tuple(parameter_bank_images(image) for image in images)
        self.active_bank = active_bank
        self.sample_id = 0
        self.scalar_samples = {}
        selector_type = ("ShaderNodeValue" if graph.tree.bl_idname == "ShaderNodeTree"
                         else "ShaderNodeMath")
        self.selector_node = graph.node(selector_type, "Grade parameter bank selector")
        if graph.tree.bl_idname == "ShaderNodeTree":
            self.selector_node.outputs["Value"].default_value = float(active_bank)
        else:
            self.selector_node.operation = "ADD"
            self.selector_node.inputs[0].default_value = float(active_bank)
            self.selector_node.inputs[1].default_value = 0.0
        self.selector = self.selector_node.outputs["Value"]
        if graph.tree.bl_idname == "CompositorNodeTree":
            self.sources = {}
            for role in PARAMETER_ROLES:
                selected = graph.node(
                    'CompositorNodeSwitch', f'Grade active {role} bank',
                )
                graph.connect(self.selector, selected.inputs['Switch'])
                selected[PARAMETER_SAMPLE_SELECTOR] = True
                selected[PARAMETER_SAMPLE_KIND] = 'image'
                selected[PARAMETER_SAMPLE_ROLE] = role
                for bank, bundle in enumerate(self.bundles):
                    source = graph.node('CompositorNodeImage', f'Grade {role} bank {bank}')
                    source.image = bundle[role]
                    self._tag_reader(source, bank, role)
                    graph.connect(source.outputs['Image'],
                                  selected.inputs['Off' if bank == 0 else 'On'])
                self.sources[role] = selected.outputs['Image']
        self.selector_node[PARAMETER_SELECTOR] = True

    def sample(self, slot):
        if slot not in self.scalar_samples:
            uv = self.graph.vector(((slot + .5) / PARAMETER_SHAPE[1], .5, 1.))
            self.scalar_samples[slot] = self.sample_uv(uv, label=f"Grade parameter slot {slot}")
        return self.scalar_samples[slot]

    def indexed(self, base, index, *, stride=1):
        # Every nearest sample is centered on a texel. With a power-of-two
        # width of 512, every possible coordinate is exact even in binary16.
        width = PARAMETER_SHAPE[1]
        u = self.graph.madd(stride / width, index, (base + .5) / width)
        return self.sample_uv(self.graph.vector((u, .5, 1.)), label=f"Grade records from slot {base}")

    @staticmethod
    def _tag_reader(node, bank, role):
        node[PARAMETER_READER] = True
        node[PARAMETER_READER_BANK] = bank
        node[PARAMETER_READER_ROLE] = role

    def sample_uv(self, uv, *, label="Grade parameter texel", role='parameter',
                  interpolation='Closest'):
        graph = self.graph
        sample_id = self.sample_id
        self.sample_id += 1
        if graph.tree.bl_idname == "ShaderNodeTree":
            branches = []
            for bank, bundle in enumerate(self.bundles):
                branch = graph._sample_shader_uv(
                    bundle[role], uv, 'Closest', f'{label} bank {bank}',
                )
                branches.append(branch)
            low, high = branches
            selected = (graph.vselect(self.selector, high[0], low[0]),
                        graph.select(self.selector, high[1], low[1]))
            for value, kind in zip(selected, ("vector", "alpha")):
                value.node[PARAMETER_SAMPLE_SELECTOR] = True
                value.node[PARAMETER_SAMPLE_ID] = sample_id
                value.node[PARAMETER_SAMPLE_KIND] = kind
                value.node[PARAMETER_SAMPLE_ROLE] = role
            return selected

        sample = graph.node('CompositorNodeMapUV', label)
        sample.inputs['Interpolation'].default_value = (
            'Nearest' if interpolation == 'Closest' else 'Bilinear'
        )
        sample.inputs['Extension X'].default_value = 'Extend'
        sample.inputs['Extension Y'].default_value = 'Extend'
        graph.connect(self.sources[role], sample.inputs['Image'])
        graph.connect(uv, sample.inputs['UV'])
        sample[PARAMETER_SAMPLE_ID] = sample_id
        sample[PARAMETER_SAMPLE_ROLE] = role
        separate = graph.node('CompositorNodeSeparateColor', f'{label} channels')
        separate.mode = 'RGB'
        graph.connect(sample.outputs['Image'], separate.inputs['Image'])
        separate[PARAMETER_SAMPLE_ID] = sample_id
        separate[PARAMETER_SAMPLE_ROLE] = role
        return sample.outputs['Image'], separate.outputs['Alpha']

    def matrix(self, rgb):
        graph = self.graph
        red, green, blue = graph.split(rgb)
        red_delta = graph.vscale(self.sample(MATRIX_RED_SLOT)[0], graph.sub(red, green))
        blue_delta = graph.vscale(self.sample(MATRIX_BLUE_SLOT)[0], graph.sub(blue, green))
        neutral = graph.vscale(self.sample(MATRIX_NEUTRAL_SLOT)[0], green)
        return graph.vadd(graph.vadd(red_delta, blue_delta), neutral)

    def output_matrix(self, vector):
        graph = self.graph
        red, green, blue = graph.split(vector)
        rows = tuple(self.sample(slot) for slot in OUTPUT_MATRIX_ROW_SLOTS)
        row_components = tuple(graph.split(row[0]) for row in rows)
        red_direction = graph.vector(tuple(row[0] for row in row_components))
        blue_direction = graph.vector(tuple(row[2] for row in row_components))
        neutral_gain = graph.vector(tuple(row[1] for row in rows))
        red_delta = graph.vscale(red_direction, graph.sub(red, green))
        blue_delta = graph.vscale(blue_direction, graph.sub(blue, green))
        neutral = graph.vscale(neutral_gain, green)
        return graph.vadd(graph.vadd(red_delta, blue_delta), neutral)


def build_grade_group(prepared, tree_type="ShaderNodeTree", *,
                       name="Perceptual Grade", diagnostics=False,
                       parameter_images=None, parameter_image=None,
                       active_bank=0, generation=0, node_attribution=None,
                       graph_type=ParameterGraph):
    """Build the fixed Grade tree and optionally record surviving nodes by phase."""
    if tree_type not in TREE_TYPES:
        raise ValueError("Grade nodes require a Shader or Compositor tree")
    parameters = prepared.parameters or prepare_parameters(prepared)
    if parameter_image is not None:
        if parameter_images is not None:
            raise ValueError("Pass parameter_images or parameter_image, not both")
        raise ValueError("Grade requires two complete parameter banks")
    elif parameter_images is not None:
        parameter_images = tuple(parameter_images)
    import bpy

    tree = bpy.data.node_groups.new(name, tree_type)
    graph = graph_type(tree, prepared)
    borrowed_images = ()
    accounted = set()
    attribution = {}

    def record_nodes(bucket):
        if node_attribution is None:
            return
        existing = {node.as_pointer() for node in tree.nodes}
        attribution.setdefault(bucket, set()).update(existing - accounted)
        accounted.update(existing)

    try:
        if parameter_images is not None:
            borrowed_images = tuple(image for bank in parameter_images
                                    for image in parameter_bank_images(bank).values())
        graph.parameters = ParameterBindings(
            graph, parameters, parameter_images, active_bank=active_bank,
        )
        record_nodes("parameter_binding_aux")
        for key, image in zip(PARAMETER_BANK_BINDINGS, graph.parameters.images):
            tree[key] = image
        tree[PARAMETER_ACTIVE_BANK] = active_bank
        tree[PARAMETER_GENERATION] = int(generation)
        color_input = tree.interface.new_socket(
            name="Color", in_out="INPUT", socket_type="NodeSocketColor",
        )
        color_input.default_value = (0., 0., 0., 1.)
        if tree_type == "ShaderNodeTree":
            tree.interface.new_socket(
                name="Alpha", in_out="INPUT", socket_type="NodeSocketFloat",
            ).default_value = 1.
        add_output_inputs(tree)
        affected_input = tree.interface.new_socket(
            name="Affected Only", in_out="INPUT", socket_type="NodeSocketFloat",
        )
        affected_input.default_value = 0.
        affected_input.min_value, affected_input.max_value = 0., 1.
        if hasattr(affected_input, "hide_value"):
            affected_input.hide_value = True
        tree.interface.new_socket(
            name="Color", in_out="OUTPUT", socket_type="NodeSocketColor",
        )
        if tree_type == "ShaderNodeTree" or diagnostics:
            tree.interface.new_socket(
                name="Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat",
            )
        if diagnostics:
            for socket_name in ("Decode Valid", "Pole Margin", "Saturated"):
                tree.interface.new_socket(
                    name=socket_name, in_out="OUTPUT", socket_type="NodeSocketFloat",
                )

        source = tree.nodes.new("NodeGroupInput")
        output = tree.nodes.new("NodeGroupOutput")
        output.is_active_output = True
        record_nodes("group_endpoints_aux")
        source_color = source.outputs["Color"]
        cones = graph.parameters.matrix(source_color)
        state = graph.encode_open_cones(cones)
        record_nodes("linear")
        state, density = graph.warp6(state, defer_density=True)
        record_nodes("warp")
        state = graph.tone(state, density=density)
        record_nodes("tone")
        state = graph.regional(state)
        record_nodes("appearance")
        state = graph.black(state)
        record_nodes("black")
        # Remaining stages only scale the opponent vector by positive
        # factors. Its eccentricity is unchanged all the way to decode.
        state, direction, opponent_gain = graph.toning_with_direction(state)
        record_nodes("toning")
        state = graph.saturate(state)
        record_nodes("appearance")
        state = graph.expose(state, direction=direction)
        record_nodes("warp_exposure")
        decoded = graph.decode_chart(state.J_A, state.a, state.b, opponent_gain=opponent_gain)
        identity = graph._parameter_lanes(GRADE_FLAGS_SLOT)[2]
        opened = graph.vselect(identity, source_color, decoded.color)
        record_nodes("decode_aux")
        mapped = apply_output(graph, opened, source, prepared.space)
        # Both possible values of opened are checked. The identity path
        # observes the input below and the decoder validates its RGB vector
        # before selection.
        color, output_valid = finite_color(
            graph, mapped,
            observed=(state.J_A, state.a, state.b, *graph.split(source_color)),
            valid=graph.select(identity, 1., decoded.valid),
        )
        record_nodes("output")
        if tree_type == "ShaderNodeTree":
            alpha = source.outputs["Alpha"]
        else:
            separate = graph.node("CompositorNodeSeparateColor")
            separate.mode = "RGB"
            graph.connect(source.outputs["Color"], separate.inputs["Image"])
            alpha = separate.outputs["Alpha"]
            restore = graph.node("CompositorNodeSetAlpha")
            restore.inputs["Type"].default_value = "Replace Alpha"
            graph.connect(color, restore.inputs["Image"])
            graph.connect(alpha, restore.inputs["Alpha"])
            color = restore.outputs["Image"]
        record_nodes("alpha_restore_aux")
        graph.connect(color, output.inputs["Color"])
        if tree_type == "ShaderNodeTree" or diagnostics:
            graph.connect(alpha, output.inputs["Alpha"])
        if diagnostics:
            for value, socket_name in (
                (output_valid, "Decode Valid"),
                (decoded.pole_margin, "Pole Margin"),
                (getattr(state, "saturated", 0.), "Saturated"),
            ):
                graph.connect(value, output.inputs[socket_name])
        for node in tree.nodes:
            image = getattr(node, 'image', None)
            if image is None:
                continue
            for bank, bundle in enumerate(graph.parameters.bundles):
                for role, candidate in bundle.items():
                    if image == candidate:
                        graph.parameters._tag_reader(node, bank, role)
                        break
        readers = tuple(
            node for node in tree.nodes if node.get(PARAMETER_READER)
        )
        sample_groups = {}
        for node in tree.nodes:
            sample_id = node.get(PARAMETER_SAMPLE_ID)
            if sample_id is not None:
                sample_groups.setdefault(sample_id, []).append(node)
        _prune_unused(
            tree, output, retained_nodes=readers,
            paired_groups=tuple(tuple(nodes) for nodes in sample_groups.values()),
        )
        if node_attribution is not None:
            live_nodes = {node.as_pointer(): node.name for node in tree.nodes}
            if set(live_nodes) - accounted:
                raise RuntimeError("Grade template has nodes without stage attribution")
            node_attribution.clear()
            node_attribution.update({
                bucket: sorted(live_nodes[pointer] for pointer in pointers
                               if pointer in live_nodes)
                for bucket, pointers in attribution.items()
            })
        tree["_perceptual_grade_complete"] = True
        return BuiltGrade(tree, tuple(graph.images), tuple(graph.helper_groups),
                          prepared, count_nodes(tree, graph.images),
                          borrowed_images)
    except BaseException:
        bpy.data.node_groups.remove(tree, do_unlink=True)
        for helper in graph.helper_groups:
            if helper.users == 0:
                bpy.data.node_groups.remove(helper)
        for image in graph.images:
            if image not in borrowed_images and image.users == 0:
                bpy.data.images.remove(image)
        raise
