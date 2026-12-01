"""Complete fixed Grade graphs driven by two four-role parameter banks."""

from dataclasses import replace
from types import SimpleNamespace

from .graph import FLOAT_MAX, Graph, BuiltGrade, TREE_TYPES, count_nodes, _prune_unused
from .parameter_color import ParameterColorGraph
from .guard_graph import compositor_stage2_output_guard, returned_appearance
from ..kernel.color_prepare import prepare_color
from ..kernel.node_templates import (
    SLOT_SCOPE_APPEARANCE, SLOT_SCOPE_APPEARANCE_ALPHA, TEMPLATE_SLOT,
)
from ..kernel.stage2_parameters import (
    MATRIX_RED_SLOT, MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT,
    TONE_SCALARS_SLOT, TONE_DOMAIN_SLOT, OUTPUT_MATRIX_ROW_SLOTS,
    TONE_CHROMA_GAIN_SLOT, TONE_CHROMA_TONE_SLOT,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_SCHEMA, PARAMETER_SHAPE, parameter_content_signature,
    parameter_image_matches, prepare_parameters, parameter_bank_images,
    bind_parameter_bank, PARAMETER_ROLES,
)
from ..kernel.stage2_bindings import (
    PARAMETER_IMAGE, PARAMETER_BANK_BINDINGS, PARAMETER_BINDING,
    PARAMETER_ACTIVE_BANK, PARAMETER_GENERATION, PARAMETER_SELECTOR,
    PARAMETER_SAMPLE_SELECTOR, PARAMETER_SAMPLE_ID, PARAMETER_SAMPLE_KIND,
    PARAMETER_SAMPLE_BANK, PARAMETER_READER, PARAMETER_READER_BANK,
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
                self.sources[role] = []
                for bank, bundle in enumerate(self.bundles):
                    source = graph.node('CompositorNodeImage', f'Grade {role} bank {bank}')
                    source.image = bundle[role]
                    self._tag_reader(source, bank, role)
                    self.sources[role].append(source)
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

    def sample_uv(self, uv, *, label="Grade parameter texel", role='parameter'):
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

        samples = []
        for bank, source in enumerate(self.sources[role]):
            sample = graph.node(
                "CompositorNodeMapUV", f"{label} bank {bank}",
            )
            sample.inputs["Interpolation"].default_value = "Nearest"
            sample.inputs["Extension X"].default_value = "Extend"
            sample.inputs["Extension Y"].default_value = "Extend"
            graph.connect(source.outputs["Image"], sample.inputs["Image"])
            graph.connect(uv, sample.inputs["UV"])
            sample[PARAMETER_SAMPLE_ID] = sample_id
            sample[PARAMETER_SAMPLE_BANK] = bank
            sample[PARAMETER_SAMPLE_ROLE] = role
            separate = graph.node(
                "CompositorNodeSeparateColor", f"{label} bank {bank} channels",
            )
            separate.mode = "RGB"
            graph.connect(sample.outputs["Image"], separate.inputs["Image"])
            separate[PARAMETER_SAMPLE_ID] = sample_id
            separate[PARAMETER_SAMPLE_BANK] = bank
            separate[PARAMETER_SAMPLE_ROLE] = role
            samples.append(tuple(separate.outputs[name]
                                 for name in ("Red", "Green", "Blue", "Alpha")))

        inactive_weight = graph.sub(1., self.selector)
        selected = tuple(graph.add(
            graph.mul(samples[0][channel], inactive_weight),
            graph.mul(samples[1][channel], self.selector),
        ) for channel in range(4))
        combine = graph.node("CompositorNodeCombineColor", "Select sampled parameter RGB")
        combine.mode = "RGB"
        for value, name in zip(selected[:3], ("Red", "Green", "Blue")):
            graph.connect(value, combine.inputs[name])
        set_alpha = graph.node("CompositorNodeSetAlpha", "Select sampled parameter alpha")
        set_alpha.inputs["Type"].default_value = "Replace Alpha"
        graph.connect(combine.outputs["Image"], set_alpha.inputs["Image"])
        graph.connect(selected[3], set_alpha.inputs["Alpha"])
        set_alpha[PARAMETER_SAMPLE_SELECTOR] = True
        set_alpha[PARAMETER_SAMPLE_ID] = sample_id
        set_alpha[PARAMETER_SAMPLE_ROLE] = role
        return set_alpha.outputs["Image"], selected[3]

    def sample_field(self, role, table, coordinate, row, *, interpolation='Linear'):
        """Read discrete records or interpolate along the field's scalar axis."""
        graph = self.graph
        height, width, _ = table.pixels.shape

        def sample(x):
            uv = graph.vector((graph.madd(1. / width, x, .5 / width),
                               graph.madd(1. / height, row, .5 / height), 1.))
            color, alpha = self.sample_uv(uv, role=role, label='Grade ' + role)
            return (*graph.split(color), alpha)

        if interpolation == 'Closest':
            return sample(coordinate)
        if table.segments > 1:
            segment = graph.minimum(table.segments - 1,
                graph.op('FLOOR', graph.div(coordinate, table.segment_cells)))
            coordinate = graph.sub(coordinate, graph.mul(segment, table.segment_cells))
            row = graph.madd(row, table.segments, segment)
        coordinate = graph.clamp(coordinate, 0., width - 1.)
        low = graph.op('FLOOR', coordinate)
        high = graph.minimum(width - 1., graph.add(low, 1.))
        fraction = graph.sub(coordinate, low)
        left, right = sample(low), sample(high)
        return tuple(graph.madd(fraction, graph.sub(b, a), a)
                     for a, b in zip(left, right))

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
        return self.graph.vector(tuple(
            self.graph.dot(vector, self.sample(slot)[0])
            for slot in OUTPUT_MATRIX_ROW_SLOTS
        ))


def _scope_tap(graph, decoded, source_color, alpha):
    """Leave a private, manifest-validated output tap for the scope helper."""
    appearance = returned_appearance(graph, decoded)
    values = (appearance.J_A, appearance.a, appearance.b)
    shader = graph.tree.bl_idname == "ShaderNodeTree"
    valid = decoded.valid
    observed = (*values, alpha)
    if shader:
        observed = (*observed, *graph.split(source_color), *graph.split(decoded.color))
    for value in observed:
        valid = graph.mul(valid, graph.lt(graph.abs(value), FLOAT_MAX))
    opacity = graph.mul(valid, graph.maximum(0., graph.minimum(1., alpha)))
    opacity.node[TEMPLATE_SLOT] = SLOT_SCOPE_APPEARANCE_ALPHA

    kind = "ShaderNodeCombineColor" if shader else "CompositorNodeCombineColor"
    packed = graph.node(kind, "Scope final appearance")
    packed.mode = "RGB"
    for value, name in zip(values, ("Red", "Green", "Blue")):
        clean = graph.maximum(-65504., graph.minimum(65504., value))
        # Shader AOVs average subpixel samples before readback. Weight the
        # coordinates by opacity now and recover the straight values there.
        graph.connect(graph.mul(clean, opacity) if shader else clean, packed.inputs[name])
    packed[TEMPLATE_SLOT] = SLOT_SCOPE_APPEARANCE


def build_stage2_group(prepared, tree_type="ShaderNodeTree", *,
                       name="Perceptual Grade", diagnostics=False,
                       parameter_images=None, parameter_image=None,
                       active_bank=0, generation=0, node_attribution=None):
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
    graph = ParameterGraph(tree, prepared)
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
        appearance = graph.encode_cones(graph.parameters.matrix(source.outputs["Color"]))
        record_nodes("stage_1_linear")
        toned = graph.tone(appearance, force=True)
        record_nodes("stage_2_tone")
        guarded = graph.color_and_guard(toned)
        record_nodes("stage_3_color")
        decoded = (compositor_stage2_output_guard(graph, guarded, source=source.outputs["Color"],
                                                 retained_tone=toned)
                   if tree_type == "CompositorNodeTree" else graph.output_guard(guarded))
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
        _scope_tap(graph, decoded, source.outputs["Color"], alpha)
        record_nodes("scope_plot_support_aux")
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
        private_roots = tuple(
            node for node in tree.nodes if node.get(TEMPLATE_SLOT)
        )
        readers = tuple(
            node for node in tree.nodes if node.get(PARAMETER_READER)
        )
        sample_groups = {}
        for node in tree.nodes:
            sample_id = node.get(PARAMETER_SAMPLE_ID)
            if sample_id is not None:
                sample_groups.setdefault(sample_id, []).append(node)
        _prune_unused(
            tree, output, extra_roots=private_roots, retained_nodes=readers,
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
