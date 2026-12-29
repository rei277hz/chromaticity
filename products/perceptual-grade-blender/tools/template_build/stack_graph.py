"""Build-only Stack graph emitter used by the Buck template generator."""

from .graph import Graph
from .stack_lut_graph import append_lut_lookup
from ..kernel.prepare import prepare_tone
from .output_graph import add_output_inputs, apply_output


def build_stack_group(prepared, tree_type, *, name="Perceptual Grade Stack"):
    """Emit one Stack topology; runtime uses the generated template instead."""
    import bpy

    if tree_type not in ("ShaderNodeTree", "CompositorNodeTree"):
        raise ValueError("Grade Stack nodes require a Shader or Compositor tree")
    tone = prepare_tone()
    tree = bpy.data.node_groups.new(name, tree_type)
    graph = Graph(tree, tone)
    try:
        color_input = tree.interface.new_socket(
            name="Color", in_out="INPUT", socket_type="NodeSocketColor")
        color_output = tree.interface.new_socket(
            name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
        alpha_input = alpha_output = None
        if tree_type == "ShaderNodeTree":
            alpha_input = tree.interface.new_socket(
                name="Alpha", in_out="INPUT", socket_type="NodeSocketFloat")
            alpha_input.default_value = 1.0
            alpha_output = tree.interface.new_socket(
                name="Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
        add_output_inputs(tree)
        affected_input = tree.interface.new_socket(
            name="Affected Only", in_out="INPUT", socket_type="NodeSocketFloat")
        affected_input.default_value = 0.
        affected_input.min_value, affected_input.max_value = 0., 1.
        if hasattr(affected_input, "hide_value"):
            affected_input.hide_value = True
        source = tree.nodes.new("NodeGroupInput")
        sink = tree.nodes.new("NodeGroupOutput")
        sink.is_active_output = True
        scene_rgb = append_lut_lookup(graph, prepared.cube, source.outputs[color_input.name])
        from .compositor_output import finite_color
        transformed = finite_color(graph, apply_output(graph, scene_rgb, source, prepared.cube.space),
                                   observed=graph.split(scene_rgb))[0]
        if tree_type == "ShaderNodeTree":
            graph.connect(transformed, sink.inputs[color_output.name])
            graph.connect(source.outputs[alpha_input.name], sink.inputs[alpha_output.name])
        else:
            separate = graph.node("CompositorNodeSeparateColor")
            separate.mode = "RGB"
            graph.connect(source.outputs[color_input.name], separate.inputs["Image"])
            restore = graph.node("CompositorNodeSetAlpha")
            restore.inputs["Type"].default_value = "Replace Alpha"
            graph.connect(transformed, restore.inputs["Image"])
            graph.connect(separate.outputs["Alpha"], restore.inputs["Alpha"])
            graph.connect(restore.outputs["Image"], sink.inputs[color_output.name])
        return tree, tuple(graph.images)
    except BaseException:
        bpy.data.node_groups.remove(tree, do_unlink=True)
        for image in graph.images:
            if image.users == 0:
                bpy.data.images.remove(image)
        raise


__all__ = ("build_stack_group",)

