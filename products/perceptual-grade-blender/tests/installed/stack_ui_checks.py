"""Verify native sidebar control ownership for the current six-stage Grade."""

from types import SimpleNamespace
from unittest.mock import patch


class Layout:
    def __init__(self, parent=None):
        self.parent = parent
        self.enabled = True
        if parent is None:
            self.labels = []
            self.operators = []
            self.properties = []
            self.context = {}
            self.property_states = []
            self.operator_states = []
            self.operator_options = []
            self.templates = []
            self.rows = []
        else:
            for name in ("labels", "operators", "properties", "context", "property_states",
                         "operator_states", "operator_options", "templates", "rows"):
                setattr(self, name, getattr(parent, name))

    @property
    def effective_enabled(self):
        return self.enabled and (self.parent is None or self.parent.effective_enabled)

    def context_pointer_set(self, name, value):
        # Blender accepts RNA pointers here, never an integer row index.
        assert callable(getattr(value, "as_pointer", None)), (name, value)
        self.context[name] = value

    def row(self, **_kwargs):
        layout = Layout(self)
        self.rows.append(layout)
        return layout

    def column(self, **_kwargs):
        return Layout(self)

    def grid_flow(self, **_kwargs):
        return Layout(self)

    def box(self):
        return Layout(self)

    def prop(self, owner, name, **_kwargs):
        key = (owner.as_pointer(), name)
        self.properties.append(key)
        self.property_states.append((*key, self.effective_enabled))

    def template_ID(self, owner, name, **kwargs):
        self.templates.append((owner.as_pointer(), name, kwargs))

    def operator(self, operator_id, **kwargs):
        properties = SimpleNamespace()
        self.operators.append((operator_id, properties))
        self.operator_states.append((operator_id, self.effective_enabled))
        self.operator_options.append((operator_id, kwargs, self.effective_enabled))
        return properties

    def separator(self):
        pass

    def label(self, *, text="", **_kwargs):
        self.labels.append(text)


def check_stage_panels(nodes, tree):
    panels = (
        (nodes.PG_PT_warp, ("warp_neutral_protection",
                            *(f"warp_{field}_{index}" for field in nodes.FIELD_RANGES
                              for index in range(6)))),
        (nodes.PG_PT_toning, tuple(f"toning_{axis}_{i}" for i in range(5) for axis in "ab")),
        (nodes.PG_PT_appearance, nodes._APPEARANCE_FIELDS),
        (nodes.PG_PT_output, ("clip_negative", *nodes.OUTPUT_LIMITS)),
    )

    def assert_settings(node, owner, enabled=True):
        tree.nodes.active = node
        context = SimpleNamespace(space_data=SimpleNamespace(edit_tree=tree), area=None, window=None)
        for panel, fields in panels:
            assert panel.poll(context)
            layout = Layout()
            panel.draw(SimpleNamespace(layout=layout), context)
            expected = [] if owner is None else [
                (owner.as_pointer(), field, enabled) for field in fields
            ]
            if panel == nodes.PG_PT_output:
                expected = [
                    (node.as_pointer(), field, True)
                    for field in fields
                ]
                assert nodes._working_space() in layout.labels
            assert layout.property_states == expected, (panel.bl_idname, layout.property_states)

    shared = nodes.create_node(tree)
    local = nodes.create_per_node_node(tree)
    stack = nodes.create_stack_node(tree)
    grade = nodes._make_grade()
    other = nodes._make_grade()
    try:
        assert stack.pg_stack_backend == "GPU"
        stack_layout = Layout()
        nodes._draw_stack_node(stack, SimpleNamespace(), stack_layout)
        assert (stack.as_pointer(), "pg_stack_backend") in stack_layout.properties
        gpu_signature = nodes._settings_signature_for(stack)
        with patch.object(nodes, "_refresh_stack_policy") as refresh:
            stack.pg_stack_backend = "CPU"
            refresh.assert_called_once_with(stack)
        assert nodes._settings_signature_for(stack) != gpu_signature

        assert_settings(shared, shared.pg_settings, enabled=False)
        shared.pg_grade = grade
        assert_settings(shared, grade.pg_settings)
        assert_settings(local, local)
        tone = Layout()
        nodes._draw_tone_settings(local, tone)
        assert [name for _, name in tone.properties] == [
            "merged_black_level", "toe_lift_ev", "input_midtones_ev",
            "midtone_contrast", "white_contrast", "input_highlights_ev",
        ]
        assert_settings(stack, None)
        entry = stack.pg_stack_entries.add()
        entry.grade = grade
        second = stack.pg_stack_entries.add()
        second.grade = other
        assert_settings(stack, grade.pg_settings)
        assert not stack.clip_negative
        original = nodes._settings_signature_for(stack)
        stack.compression_strength = .75
        assert nodes._settings_signature_for(stack) == original
        assert nodes._output_settings(stack).compression_strength == .75
        assert not hasattr(grade.pg_settings, "compression_strength")
        stack.clip_negative = True
        stack.pg_active_index = 1
        assert_settings(stack, other.pg_settings)
        assert stack.clip_negative
        assert not shared.clip_negative
        assert all(not hasattr(entry.settings, "output")
                   for entry in nodes._settings_for_node(stack))
        second.enabled = False
        assert_settings(stack, None)
    finally:
        for node in (stack, local, shared):
            tree.nodes.remove(node)
        for group in (grade, other):
            if group.users == 0:
                nodes.bpy.data.node_groups.remove(group)
