"""Shared native local-Color fixtures and independent float32 handoffs."""
from types import SimpleNamespace
import numpy as np
from color_tools.template_build.graph import Graph, BuiltGrade, count_nodes
from color_tools.template_build.color_graph import ChartSockets
from color_tools.perceptual_grade_reference.chart_warp import ChartWarp
from color_tools.perceptual_grade_reference.responses import State


def stage_builder(prepared, tree_type, *, isolated=False, stage='color'):
    import bpy

    tree = bpy.data.node_groups.new('Raw Color acceptance', tree_type)
    for name, direction, kind in (
            ('Color', 'INPUT', 'NodeSocketColor'), ('Alpha', 'INPUT', 'NodeSocketFloat'),
            ('Color', 'OUTPUT', 'NodeSocketColor'), ('Alpha', 'OUTPUT', 'NodeSocketFloat'),
            ('Decode Valid', 'OUTPUT', 'NodeSocketFloat'), ('Pole Margin', 'OUTPUT', 'NodeSocketFloat'),
            ('Saturated', 'OUTPUT', 'NodeSocketFloat')):
        tree.interface.new_socket(name=name, in_out=direction, socket_type=kind)
    graph = Graph(tree, prepared)
    source, output = graph.node('NodeGroupInput'), graph.node('NodeGroupOutput')
    if isolated:
        h, a, b = graph.split(source.outputs['Color'])
        if tree_type == 'ShaderNodeTree':
            energy = source.outputs['Alpha']
        else:
            separate = graph.node('CompositorNodeSeparateColor')
            separate.mode = 'RGB'
            graph.connect(source.outputs['Color'], separate.inputs['Image'])
            energy = separate.outputs['Alpha']
        chroma = graph._color_norm(a, b)
        magnitude = graph._color_magnitude(energy, chroma)
        ja = graph.mul(graph.sign(energy), graph.sqrt(graph.abs(energy)))
        appearance = SimpleNamespace(graph=graph, H=h, a=a, b=b, energy=energy,
                                     chroma=chroma, magnitude=magnitude, J_A=ja)
    else:
        appearance = graph.tone(graph.encode_cones(
            graph.matrix(source.outputs['Color'], prepared.linear_to_cones)))
    if stage == 'color':
        state = graph.color(appearance)
    else:
        original = graph._color_input(appearance)
        chart = ChartSockets(graph, original.J_A, original.a, original.b,
                             original.saturated, original.chroma)
        if stage == 'web':
            chart = graph._chart_web(chart)
        elif stage == 'adaptance':
            chart = graph._chart_adaptance(chart)
        elif stage == 'scale':
            chart = graph._chart_scale(chart)
        else:
            raise ValueError(stage)
        state = graph._chart_state(original, chart.ja, chart.a, chart.b, chart.saturated)
    for value, name in ((state.q, 'Color'), (state.chroma, 'Alpha'),
                        (state.energy, 'Decode Valid'), (state.reference_energy, 'Pole Margin'),
                        (state.saturated, 'Saturated')):
        graph.connect(value, output.inputs[name])
    return BuiltGrade(tree, tuple(graph.images), tuple(graph.helper_groups), prepared,
                      count_nodes(tree, graph.images))


def rounded_state(state):
    limit = np.finfo(np.float32).max
    inputs = np.column_stack((np.clip(state.q, -limit, limit),
                              np.clip(state.energy, -limit, limit))).astype(np.float32)
    return inputs, State(inputs[:, :3].astype(float), inputs[:, 3].astype(float))


def local_color_state(reference: ChartWarp, stage, state):
    """Evaluate one chart stage on a signed-energy state."""
    if stage not in ('web', 'adaptance', 'scale'):
        raise ValueError(stage)
    chart = np.column_stack((state.ja, state.q[..., 1:]))
    mapped = getattr(reference, '_' + stage)(chart, inverse=False)
    return reference._state(mapped)


def local_color_frames(reference: ChartWarp, initial: State):
    """Stage 3B reference states with float32 rounding between graph handoffs."""
    _, state = rounded_state(initial)
    for stage in ('web', 'adaptance', 'scale'):
        expected = local_color_state(reference, stage, state)
        yield stage, state, expected
        _, state = rounded_state(expected)

