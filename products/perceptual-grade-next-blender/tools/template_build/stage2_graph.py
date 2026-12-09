"""Native six-stage Grade graphs driven by two parameter banks."""

from types import SimpleNamespace
import math

from .graph import Graph, AppearanceSockets, DecodeSockets, BuiltGrade, TREE_TYPES, count_nodes, _prune_unused
from .compositor_output import finite_color
from .guard_graph import output_guard, retain_legal_reset
from ..kernel.stage2_parameters import (
    MATRIX_RED_SLOT, MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT,
    AP1_OUTPUT_RED_SLOT, AP1_OUTPUT_BLUE_SLOT,
    TONE_SCALARS_SLOT, TONE_DOMAIN_SLOT, GRADE_FLAGS_SLOT, OUTPUT_MATRIX_ROW_SLOTS,
    ADAPTANCE_SCALARS_SLOT, ADAPTANCE_TARGET_SLOTS,
    APPEARANCE_GAIN_SLOT, APPEARANCE_TONE_SLOT,
    OUTPUT_SCALARS_SLOT, OUTPUT_FLAGS_SLOT, WARP_ANCHOR_SLOTS, WARP_HALF_SATURATION_SLOT,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_ROLE_SHAPES, PARAMETER_SCHEMA, PARAMETER_SHAPE, parameter_content_signature,
    parameter_image_matches, prepare_parameters, parameter_bank_images,
    bind_parameter_bank, PARAMETER_ROLES,
)
from ..kernel.stage2_bindings import (
    PARAMETER_IMAGE, PARAMETER_BANK_BINDINGS, PARAMETER_BINDING,
    PARAMETER_ACTIVE_BANK, PARAMETER_GENERATION, PARAMETER_SELECTOR,
    PARAMETER_SAMPLE_SELECTOR, PARAMETER_SAMPLE_ID, PARAMETER_SAMPLE_KIND,
    PARAMETER_READER, PARAMETER_READER_BANK,
    PARAMETER_READER_ROLE, PARAMETER_SAMPLE_ROLE, PARAMETER_ROLE,
)


class ParameterGraph(Graph):
    """Evaluate the six DCTL stages using sampled Grade parameters."""

    def _safe_hypot(self, first, second):
        scale = self.maximum(self.abs(first), self.abs(second))
        safe_scale = self.select(self.lt(0., scale), scale, 1.)
        x = self.div(first, safe_scale)
        y = self.div(second, safe_scale)
        return self.mul(scale, self.sqrt(self.madd(x, x, self.mul(y, y))))

    @staticmethod
    def _state(graph, ja, a, b, *, achromatic=None, factor=1.):
        chroma = graph._safe_hypot(a, b)
        if achromatic is None:
            achromatic = 0.
        return AppearanceSockets(graph, ja, a, b, achromatic, factor, chroma)

    def tone(self, state, *, force=False):
        """Apply Tone's lightness curve in the opened response chart."""
        if state.graph is not self:
            raise ValueError("Appearance sockets belong to another Graph")
        return self.tone_curve(state)

    def _parameter_lanes(self, slot):
        color, alpha = self.parameters.sample(slot)
        return (*self.split(color), alpha)

    def _warp_anchor(self, index):
        slots = WARP_ANCHOR_SLOTS
        first_color, first_alpha = self.parameters.sample(slots[2 * index])
        second_color, _second_alpha = self.parameters.sample(slots[2 * index + 1])
        return (*self.split(first_color), first_alpha,
                self.split(second_color)[0])

    def _warp_matrix(self, index):
        values = self._warp_anchor(index)
        _exposure, radial_spread, radial_hue, perpendicular_spread, perpendicular_hue = values
        angle = math.radians(30. + 60. * index)
        axis_x, axis_y = math.cos(angle), math.sin(angle)
        radial_angle = self.add(self.mul(math.radians(1.), radial_hue), angle)
        tangent_angle = self.add(self.mul(math.radians(1.), perpendicular_hue), angle)
        radial_gain = self.add(1., self.mul(.01, radial_spread))
        tangent_gain = self.add(1., self.mul(.01, perpendicular_spread))
        radial = self.vector((self.mul(radial_gain, self.op('COSINE', radial_angle)),
                              self.mul(radial_gain, self.op('SINE', radial_angle)), 0.))
        turned = self.vector((self.mul(tangent_gain, self.op('COSINE', tangent_angle)),
                              self.mul(tangent_gain, self.op('SINE', tangent_angle)), 0.))
        rx, ry, _ = self.split(radial)
        tx, ty, _ = self.split(turned)
        return (self.add(self.mul(rx, axis_x), self.mul(ty, axis_y)),
                self.sub(self.mul(rx, axis_y), self.mul(ty, axis_x)),
                self.sub(self.mul(ry, axis_x), self.mul(tx, axis_y)),
                self.add(self.mul(ry, axis_y), self.mul(tx, axis_x)))

    def warp_exposure_weight(self, ja, a, b):
        """Evaluate the quartic source-saturation weight in normalized chart units."""
        half_saturation = self._parameter_lanes(WARP_HALF_SATURATION_SLOT)[1]
        scale = self.maximum(self.abs(ja), self.maximum(self.abs(a), self.abs(b)))
        x, y = self.div(a, scale), self.div(b, scale)
        half = self.mul(half_saturation, self.div(ja, scale))
        chroma2 = self.madd(x, x, self.mul(y, y))
        chroma4 = self.mul(chroma2, chroma2)
        half2 = self.mul(half, half)
        # Both native Math nodes and the compute emitter define 0/0 as zero.
        return self.div(chroma4, self.madd(half2, half2, chroma4))

    def warp6(self, state):
        """Apply the six-anchor cone Warp to an AppearanceSockets state."""
        ja, a, b = state.J_A, state.a, state.b
        chromatic = self.lt(0., self.maximum(self.abs(a), self.abs(b)))
        angle = self.op('ARCTAN2', b, self.select(chromatic, a, 1.))
        angle_degrees = self.div(angle, math.radians(1.))
        position = self.div(self.op('FLOORED_MODULO',
                                    self.sub(angle_degrees, 30.), 360.), 60.)
        sector = self.minimum(5., self.op('FLOOR', position))
        fraction = self.sub(position, sector)

        # Blender math nodes do not support dynamic array indexing. Emit all
        # six matrices and select the sector's pair explicitly.
        matrices = tuple(self._warp_matrix(i) for i in range(6))
        matrix = matrices[0]
        for index in range(1, 6):
            matrix = tuple(self.select(self.op('COMPARE', sector, float(index), .25),
                                        matrices[index][lane], matrix[lane])
                           for lane in range(4))
        next_matrices = tuple(matrices[(i + 1) % 6] for i in range(6))
        next_matrix = next_matrices[0]
        for index in range(1, 6):
            next_matrix = tuple(self.select(self.op('COMPARE', sector, float(index), .25),
                                             next_matrices[index][lane], next_matrix[lane])
                                for lane in range(4))
        m00 = self._texture_mix(fraction, matrix[0], next_matrix[0])
        m01 = self._texture_mix(fraction, matrix[1], next_matrix[1])
        m10 = self._texture_mix(fraction, matrix[2], next_matrix[2])
        m11 = self._texture_mix(fraction, matrix[3], next_matrix[3])
        out_a = self.add(self.mul(m00, a), self.mul(m01, b))
        out_b = self.add(self.mul(m10, a), self.mul(m11, b))

        exposure = tuple(
            self.split(self.parameters.sample(WARP_ANCHOR_SLOTS[2 * i])[0])[0]
            for i in range(6)
        )
        stop = exposure[0]
        for index in range(1, 6):
            stop = self.select(self.op('COMPARE', sector, float(index), .25),
                               exposure[index], stop)
        next_exposure = tuple(exposure[(i + 1) % 6] for i in range(6))
        next_stop = next_exposure[0]
        for index in range(1, 6):
            next_stop = self.select(self.op('COMPARE', sector, float(index), .25),
                                    next_exposure[index], next_stop)
        hue_stops = self.madd(fraction, self.sub(next_stop, stop), stop)
        weight = self.warp_exposure_weight(ja, a, b)
        gain = self.power(2., self.mul(weight, hue_stops))
        ja = self.mul(ja, gain)
        a = self.mul(out_a, gain)
        b = self.mul(out_b, gain)
        return AppearanceSockets(self, ja, a, b, state.achromatic,
                                 1., self._safe_hypot(a, b))

    def _adaptance_target(self, height):
        # Domain's four lanes carry normalized Tone output anchors.
        anchors_color, anchors_alpha = self.parameters.sample(TONE_DOMAIN_SLOT)
        anchors = (*self.split(anchors_color), anchors_alpha)
        targets = tuple(self.parameters.sample(slot)[0] for slot in ADAPTANCE_TARGET_SLOTS)
        target = targets[3]
        for index in (2, 1, 0):
            left = self.mul(100., anchors[index])
            right = self.mul(100., anchors[index + 1])
            amount = self.clamp(self.div(self.sub(height, left), self.sub(right, left)))
            candidate = self.vadd(targets[index],
                                  self.vscale(self.vsub(targets[index + 1], targets[index]), amount))
            target = self.vselect(self.lt(height, right), candidate, target)
        low_amount = self.div(height, self.mul(100., anchors[0]))
        low_target = self.vscale(targets[0], low_amount)
        return self.vselect(self.lt(height, self.mul(100., anchors[0])), low_target, target)

    def adaptance6(self, state):
        adaptance_color, _adaptance_alpha = self.parameters.sample(ADAPTANCE_SCALARS_SLOT)
        active = self.split(adaptance_color)[1]
        height = self.abs(state.J_A)
        target = self._adaptance_target(height)
        target_a, target_b, _ = self.split(target)
        length = self._safe_hypot(target_a, target_b)
        adaptance_parameters, _adaptance_alpha = self.parameters.sample(ADAPTANCE_SCALARS_SLOT)
        half_saturation = self.split(adaptance_parameters)[0]
        reach = self.mul(half_saturation, height)
        direction = self.vdiv(target, self.vector((length,) * 3))
        a, b = state.a, state.b
        normalizer = self.maximum(self.maximum(self.abs(a), self.abs(b)),
                                  self.maximum(length, reach))
        safe_normalizer = self.select(self.lt(0., normalizer), normalizer, 1.)
        na, nb = self.div(a, safe_normalizer), self.div(b, safe_normalizer)
        dx, dy = self.split(direction)[:2]
        along = self.add(self.mul(na, dx), self.mul(nb, dy))
        across = self.sub(self.mul(nb, dx), self.mul(na, dy))
        step = self.div(length, safe_normalizer)
        reach4 = self.power(self.div(reach, safe_normalizer), 4.)
        center = self.add(reach4, self.mul(.2, self.power(step, 4.)))
        low, high = 0., 2.
        for _ in range(30):
            multiplier = self.mul(.5, self.add(low, high))
            half = self.mul(self.mul(.5, step), multiplier)
            middle = self.add(along, half)
            joint = self.add(self.mul(middle, middle), self.mul(across, across))
            half_squared = self.mul(half, half)
            middle_squared = self.mul(middle, middle)
            across_squared = self.mul(across, across)
            mean = self.add(
                reach4,
                self.add(
                    self.mul(joint, joint),
                    self.add(
                        self.mul(self.mul(2., half_squared),
                                 self.add(middle_squared, self.div(across_squared, 3.))),
                        self.mul(.2, self.power(half, 4.)),
                    ),
                ),
            )
            below = self.lt(self.mul(multiplier, mean), center)
            low = self.select(below, multiplier, low)
            high = self.select(below, high, multiplier)
        shift = self.mul(length, self.mul(.5, self.add(low, high)))
        out_a = self.add(a, self.mul(shift, dx))
        out_b = self.add(b, self.mul(shift, dy))
        source_radius = self.maximum(self.abs(a), self.abs(b))
        source_is_neutral = self.sub(1., self.lt(0., source_radius))
        target_is_active = self.lt(0., length)
        out_a = self.select(self.mul(source_is_neutral, target_is_active), target_a, out_a)
        out_b = self.select(self.mul(source_is_neutral, target_is_active), target_b, out_b)
        return self._state(self, state.J_A, self.select(active, out_a, a),
                           self.select(active, out_b, b), achromatic=state.achromatic)

    def appearance6(self, state):
        gain, contrast, pivot, crossover = self._parameter_lanes(APPEARANCE_GAIN_SLOT)
        tone_color, tone_alpha = self.parameters.sample(APPEARANCE_TONE_SLOT)
        shadow, highlight, width = self.split(tone_color)
        enabled = tone_alpha
        chroma = self._safe_hypot(state.a, state.b)
        height = self.abs(state.J_A)
        pivot_chroma = self.mul(height, self.div(self.mul(34.09902169100728 / 75., pivot),
                                                 self.sqrt(self.sub(1., self.mul(pivot, pivot)))))
        below = self.lt(chroma, pivot_chroma)
        ratio_low = self.div(self.minimum(chroma, pivot_chroma), pivot_chroma)
        ratio_high = self.div(self.minimum(pivot_chroma, chroma), chroma)
        low_gain = self.div(1., self.add(self.mul(contrast, self.sub(1., ratio_low)), ratio_low))
        high_gain = self.add(self.mul(contrast, self.sub(1., ratio_high)), ratio_high)
        total = self.mul(gain, self.select(below, low_gain, high_gain))
        after = self.mul(chroma, total)
        safe_width = self.maximum(width, .25)
        offset = self.div(self.sub(self.div(height, self.mul(100., crossover)), 1.), safe_width)
        fade = self.clamp(self.abs(offset))
        fade = self.mul(self.mul(fade, fade), self.madd(-2., fade, 3.))
        amount = self.mul(self.select(self.lt(offset, 0.), shadow, highlight), fade)
        tone_gain = self.power(2., amount)
        knee = self.mul(35. / (75. * 9.), height)
        tone_denominator = self.add(after, knee)
        tone_gain = self.add(1., self.mul(self.sub(tone_gain, 1.),
                                          self.div(after, tone_denominator)))
        total = self.mul(total, tone_gain)
        a, b = self.mul(state.a, total), self.mul(state.b, total)
        a = self.select(enabled, a, state.a)
        b = self.select(enabled, b, state.b)
        return AppearanceSockets(self, state.J_A, a, b, state.achromatic,
                                 1., self._safe_hypot(a, b))

    def export6(self, state):
        state = self.close_chart(state)
        density, pivot, knee, ceiling = self._parameter_lanes(OUTPUT_SCALARS_SLOT)
        enabled = self.split(self.parameters.sample(OUTPUT_FLAGS_SLOT)[0])[0]
        from .guard_graph import GuardedSockets, hk_guard

        raw_energy = self.mul(state.J_A, self.abs(state.J_A))
        repaired = hk_guard(self, GuardedSockets(
            self, state.H, state.a, state.b, raw_energy, raw_energy,
            chroma_value=state.chroma, ja_value=state.J_A,
        ))
        ja, a, b = repaired.J_A, repaired.a, repaired.b
        chroma = self._safe_hypot(a, b)
        threshold = self.mul(pivot, self.abs(ja))
        scale = self.maximum(chroma, threshold)
        safe_scale = self.select(self.lt(0., scale), scale, 1.)
        c = self.div(chroma, safe_scale)
        t = self.div(threshold, safe_scale)
        c_square, t_square = self.mul(c, c), self.mul(t, t)
        weight = self.div(c_square, self.add(c_square, t_square))
        density_gain = self.power(10., self.mul(self.mul(-1., density), weight))
        density_active = self.mul(self.lt(0., chroma), self.lt(0., self.abs(ja)))
        density_gain = self.select(density_active, density_gain, 1.)
        ja = self.mul(ja, density_gain)
        start = self.mul(self.abs(ja), knee)
        width = self.mul(self.abs(ja), self.maximum(self.sub(ceiling, knee), 0.))
        excess = self.maximum(self.sub(chroma, start), 0.)
        mapped = self.add(start, self.mul(width, self.div(excess, self.add(width, excess))))
        saturation_gain = self.div(mapped, chroma)
        saturation_gain = self.select(self.lt(0., chroma), saturation_gain, 1.)
        compression_gain = self.select(enabled, saturation_gain, 1.)
        compression_gain = self.select(self.lt(start, chroma), compression_gain, 1.)
        a, b = self.mul(a, compression_gain), self.mul(b, compression_gain)
        return AppearanceSockets(self, ja, a, b, state.achromatic,
                                 state.factor, self._safe_hypot(a, b))


class ParameterBindings:
    """Compose fixed texel reads with Graph; no update edits any socket."""

    def __init__(self, graph, parameters, images=None, *, active_bank=0):
        self.graph = graph
        if active_bank not in (0, 1):
            raise ValueError("Stage 2 active bank must be 0 or 1")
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
                raise ValueError("Stage 2 requires two distinct parameter images")
            for image in images:
                if (image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                        or tuple(image.size) != (PARAMETER_SHAPE[1], PARAMETER_SHAPE[0])):
                    raise ValueError("Invalid shared Stage 2 parameter image")
                for role_image in parameter_bank_images(image).values():
                    if role_image is not None and role_image not in graph.images:
                        graph.images.append(role_image)
        if len(images) != 2:
            raise ValueError("Stage 2 requires exactly two parameter banks")
        for image in images:
            if (image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                    or tuple(image.size) != (PARAMETER_SHAPE[1], PARAMETER_SHAPE[0])
                    or not parameter_image_matches(image)):
                raise ValueError("Invalid Stage 2 parameter bank")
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
        scalars, high = self.sample(TONE_SCALARS_SLOT)
        black, span, slope = graph.split(scalars)
        # Tone owns only the scalar lightness curve. Appearance and Output
        # controls are read by their dedicated stage methods below.
        grade_flags = graph.split(self.sample(GRADE_FLAGS_SLOT)[0])
        curve_active = grade_flags[0]
        self.tone = SimpleNamespace(
            active=curve_active, black=black, span=span, slope=slope, high=high,
        )
        # Tone Domain carries the four normalized output anchors. The table
        # domain is packed in the second lane of the Grade flags record.
        self.domain = grade_flags[1]

    def sample(self, slot):
        if slot not in self.scalar_samples:
            uv = self.graph.vector(((slot + .5) / PARAMETER_SHAPE[1], .5, 1.))
            self.scalar_samples[slot] = self.sample_uv(uv, label=f"Grade parameter slot {slot}")
        return self.scalar_samples[slot]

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

    def sample_field(self, role, table, coordinate, row, *, interpolation='Linear',
                     physical_row=False):
        """Read discrete records or interpolate along the field's scalar axis."""
        graph = self.graph
        height, width, _ = PARAMETER_ROLE_SHAPES[role]

        def sample(x):
            uv = graph.vector((graph.madd(1. / width, x, .5 / width),
                               graph.madd(1. / height, row, .5 / height), 1.))
            return self.sample_uv(
                uv, role=role, label='Grade ' + role,
                interpolation=interpolation,
            )

        if table.segments > 1 and interpolation != 'Closest' and not physical_row:
            segment = graph.minimum(table.segments - 1,
                graph.op('FLOOR', graph.div(coordinate, table.segment_cells)))
            coordinate = graph.sub(coordinate, graph.mul(segment, table.segment_cells))
            row = graph.madd(row, table.segments, segment)
        if interpolation != 'Closest':
            coordinate = graph.clamp(coordinate, 0., width - 1.)
        if interpolation == 'Closest' or graph.tree.bl_idname == 'CompositorNodeTree':
            color, alpha = sample(coordinate)
        else:
            # Interpolate the RGB coefficients together. Nearest texels keep
            # both Shader reads at level zero even under viewport minification.
            low = graph.op('FLOOR', coordinate)
            fraction = graph.sub(coordinate, low)
            left, right = sample(low), sample(graph.add(low, 1.))
            color = graph._texture_mix(fraction, left[0], right[0], vector=True)
            alpha = graph._texture_mix(fraction, left[1], right[1])
        return (*graph.split(color), alpha)

    def sample_rect_field(self, role, x, y, first_row, cells):
        """Return the three RGB coefficients at this physical rectangle coordinate."""
        graph = self.graph
        height, width, _ = PARAMETER_ROLE_SHAPES[role]

        def uv(column, row):
            return graph.vector((graph.madd(1. / width, column, .5 / width),
                                 graph.madd(1. / height, row, (first_row + .5) / height),
                                 1.))
        label = 'Grade ' + role + ' Scale weights'
        if graph.tree.bl_idname == 'CompositorNodeTree':
            rgb, _ = self.sample_uv(uv(x, y), role=role, label=label, interpolation='Linear')
            return graph.split(rgb)

        # Sample level zero explicitly. The last endpoint uses fraction one
        # in the last cell, keeping all four reads inside the rectangle.
        x0 = graph.minimum(cells - 1., graph.op('FLOOR', x))
        y0 = graph.minimum(cells - 1., graph.op('FLOOR', y))
        origin = uv(x0, y0)
        tx, ty = graph.sub(x, x0), graph.sub(y, y0)

        def texel(dx, dy):
            position = graph.vadd(origin, (dx / width, dy / height, 0.)) if dx or dy else origin
            return self.sample_uv(position, role=role, label=label)[0]

        lower = graph._texture_mix(tx, texel(0, 0), texel(1, 0), vector=True)
        upper = graph._texture_mix(tx, texel(0, 1), texel(1, 1), vector=True)
        return graph.split(graph._texture_mix(ty, lower, upper, vector=True))

    @property
    def image(self):
        """Compatibility view for graph helpers that expect one tone image."""
        return self.images[self.active_bank]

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

    def ap1_to_scene(self, rgb):
        graph = self.graph
        red, green, blue = graph.split(rgb)
        red_delta = graph.vscale(self.sample(AP1_OUTPUT_RED_SLOT)[0], graph.sub(red, green))
        blue_delta = graph.vscale(self.sample(AP1_OUTPUT_BLUE_SLOT)[0], graph.sub(blue, green))
        converted = graph.vadd(graph.vadd(red_delta, blue_delta), graph.vector((green,) * 3))
        # Keep the tested AP1 value, including exact zeros at limiting faces.
        return graph.vselect(self.sample(GRADE_FLAGS_SLOT)[1], rgb, converted)


def build_stage2_group(prepared, tree_type="ShaderNodeTree", *,
                       name="Perceptual Grade", diagnostics=False,
                       parameter_images=None, parameter_image=None,
                       active_bank=0, generation=0, node_attribution=None,
                       graph_type=ParameterGraph):
    """Build the fixed Grade tree and optionally record surviving nodes by phase."""
    if tree_type not in TREE_TYPES:
        raise ValueError("Grade nodes require a Shader or Compositor tree")
    if prepared.table is None:
        raise ValueError("Grade requires a complete Tone table")
    parameters = prepared.parameters or prepare_parameters(prepared)
    if parameter_image is not None:
        if parameter_images is not None:
            raise ValueError("Pass parameter_images or parameter_image, not both")
        raise ValueError("Grade requires two complete four-role parameter banks")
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
        attribution[bucket] = existing - accounted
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
        state = graph.encode_cones(cones, open_chart=True)
        record_nodes("stage_1_linear")
        state = graph.warp6(state)
        record_nodes("stage_2_warp")
        state = graph.tone(state)
        record_nodes("stage_3_tone")
        state = graph.adaptance6(state)
        record_nodes("stage_4_adaptance")
        state = graph.appearance6(state)
        record_nodes("stage_5_appearance")
        state = graph.export6(state)
        record_nodes("stage_6_export")
        guarded = output_guard(graph, state)
        decoded = retain_legal_reset(graph, guarded, source_color, cones)
        record_nodes("decode_aux")
        color, output_valid = finite_color(
            graph,
            decoded.color,
            observed=(state.J_A, state.a, state.b, *graph.split(source_color)),
            valid=decoded.valid,
        )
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
                (decoded.saturated, "Saturated"),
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
        tree["_perceptual_grade_stage2_complete"] = True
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
