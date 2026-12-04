"""Complete fixed Grade graphs driven by two four-role parameter banks."""

from dataclasses import replace
from types import SimpleNamespace

from .graph import Graph, BuiltGrade, TREE_TYPES, count_nodes, _prune_unused
from .color_graph import COLOR_NODE_COMPONENTS
from .parameter_color import ParameterColorGraph
from .guard_graph import compositor_stage2_output_guard, retain_legal_reset
from ..kernel.color_prepare import prepare_color
from ..kernel.stage2_parameters import (
    MATRIX_RED_SLOT, MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT,
    TONE_SCALARS_SLOT, TONE_DOMAIN_SLOT, OUTPUT_MATRIX_ROW_SLOTS,
    TONE_CHROMA_GAIN_SLOT, TONE_CHROMA_TONE_SLOT,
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


class ParameterGraph(ParameterColorGraph, Graph):
    pass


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
        gains, chroma_active = self.sample(TONE_CHROMA_GAIN_SLOT)
        stops, curve_active = self.sample(TONE_CHROMA_TONE_SLOT)
        self.tone = SimpleNamespace(
            active=curve_active, black=black, span=span, slope=slope, high=high,
            chroma_parameters=graph.split(gains), chroma_active=chroma_active,
            chroma_tone=graph.split(stops),
        )
        self.domain = graph.split(self.sample(TONE_DOMAIN_SLOT)[0])[0]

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


def build_stage2_group(prepared, tree_type="ShaderNodeTree", *,
                       name="Perceptual Grade", diagnostics=False,
                       parameter_images=None, parameter_image=None,
                       active_bank=0, generation=0, node_attribution=None,
                       graph_type=ParameterGraph):
    """Build the fixed Grade tree and optionally record surviving nodes by phase."""
    if tree_type not in TREE_TYPES:
        raise ValueError("Grade nodes require a Shader or Compositor tree")
    if prepared.table is None or prepared.boundary is None:
        raise ValueError("Grade requires a complete Tone table and boundary")
    if not prepared.color.full_fields:
        prepared = replace(prepared, color=prepare_color(
            prepared.color.settings, prepared.tone, full_fields=True,
            previous=prepared.color), full_fields=True)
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
    graph._color_node_attribution = (
        {component: set() for component in COLOR_NODE_COMPONENTS}
        if node_attribution is not None else None
    )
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
        appearance = graph.encode_cones(cones)
        record_nodes("stage_1_linear")
        toned = graph.tone(appearance, force=True)
        record_nodes("stage_2_tone")
        guarded = graph.color_and_guard(toned)
        record_nodes("stage_3_color")
        if tree_type == "CompositorNodeTree":
            decoded = compositor_stage2_output_guard(
                graph, guarded, source=source_color, retained_tone=toned, source_cones=cones)
        else:
            decoded = retain_legal_reset(graph, graph.output_guard(guarded), source_color,
                                        cones, guarded)
        record_nodes("output_projection_guard_aux")
        if tree_type == "ShaderNodeTree":
            color, alpha = decoded.color, source.outputs["Alpha"]
        else:
            separate = graph.node("CompositorNodeSeparateColor")
            separate.mode = "RGB"
            graph.connect(source.outputs["Color"], separate.inputs["Image"])
            alpha = separate.outputs["Alpha"]
            restore = graph.node("CompositorNodeSetAlpha")
            restore.inputs["Type"].default_value = "Replace Alpha"
            graph.connect(decoded.color, restore.inputs["Image"])
            graph.connect(alpha, restore.inputs["Alpha"])
            color = restore.outputs["Image"]
        record_nodes("alpha_restore_aux")
        graph.connect(color, output.inputs["Color"])
        if tree_type == "ShaderNodeTree" or diagnostics:
            graph.connect(alpha, output.inputs["Alpha"])
        if diagnostics:
            for value, socket_name in (
                (decoded.valid, "Decode Valid"),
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
            stage_nodes = attribution["stage_3_color"]
            component_nodes = {
                component: set(pointers)
                for component, pointers in graph._color_node_attribution.items()
            }
            assigned = set().union(*component_nodes.values())
            if assigned - stage_nodes:
                raise RuntimeError("Color component attribution includes nodes outside Stage 3")
            component_nodes["remaining_color"].update(stage_nodes - assigned)
            node_attribution.clear()
            node_attribution.update({
                bucket: sorted(live_nodes[pointer] for pointer in pointers
                               if pointer in live_nodes)
                for bucket, pointers in attribution.items()
            })
            components = {
                component: sorted(live_nodes[pointer] for pointer in pointers
                                  if pointer in live_nodes)
                for component, pointers in component_nodes.items()
            }
            node_attribution["stage_3_color_components"] = components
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
