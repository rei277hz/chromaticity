"""Verify native sidebar control ownership for the current six-stage Grade."""

from types import SimpleNamespace
from unittest.mock import Mock, patch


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
        (nodes.PG_PT_output, nodes._OUTPUT_FIELDS),
    )

    def assert_settings(node, owner, enabled=True):
        tree.nodes.active = node
        node.select = True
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
                    (node.as_pointer(), field, field not in nodes.OUTPUT_LIMITS or node.compression_enabled)
                    for field in fields
                ]
                assert nodes._working_space() in layout.labels
            assert layout.property_states == expected, (panel.bl_idname, layout.property_states)
        for panel in (nodes.PG_PT_linear, nodes.PG_PT_tone, *(p for p, _ in panels)):
            header = Layout()
            panel.draw_header_preset(SimpleNamespace(layout=header, section=panel.section), context)
            (action, can_reset), = header.operator_states
            assert action == nodes.PG_OT_reset_section.bl_idname
            assert can_reset == (panel == nodes.PG_PT_output or (enabled and owner is not None))
            assert header.operators[0][1].section == panel.section
        node.select = False
        assert not nodes.PG_PT_linear.poll(context) and not nodes.PG_PT_gizmo.poll(context)
        node.select = True

    shared = nodes.create_node(tree)
    local = nodes.create_per_node_node(tree)
    stack = nodes.create_stack_node(tree)
    grade = nodes._make_grade()
    other = nodes._make_grade()
    try:
        assert (shared.width, local.width, stack.width) == (320, 320, 400)
        _check_pencils(nodes, tree, shared, local, stack)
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
        linear = Layout()
        nodes._draw_linear_settings(local, linear)
        assert local.pg_working_white == nodes.localization.tr("label.working_white")
        assert "ACEScg" in local.bl_rna.properties["pg_working_white"].description
        assert (local.as_pointer(), "pg_working_white") in linear.properties
        tone = Layout()
        nodes._draw_tone_settings(local, tone)
        assert not tone.labels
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
        layout = Layout()
        nodes._draw_stack_node(stack, SimpleNamespace(), layout)
        assert [row[0] for row in layout.templates] == [e.as_pointer() for e in stack.pg_stack_entries]
        assert all(options.get("icon") != "GREASEPENCIL" for _, options, _ in layout.operator_options)
        assert any(options.get("icon") == "RADIOBUT_ON" for _, options, _ in layout.operator_options)
        assert stack.compression_enabled and not stack.clip_negative
        stack.compression_enabled = False
        assert_settings(stack, grade.pg_settings)
        original = nodes._settings_signature_for(stack)
        stack.compression_enabled = True
        stack.compression_reach = .75
        assert nodes._settings_signature_for(stack) == original
        assert nodes._output_settings(stack).compression_reach == .75
        assert not hasattr(grade.pg_settings, "compression_reach")
        stack.clip_negative = True
        stack.select = False
        stack.pg_active_index = 1
        assert stack.select and tree.nodes.active == stack
        assert_settings(stack, other.pg_settings)
        assert stack.clip_negative
        assert not shared.clip_negative
        # A Stack section reset follows its selected Grade, except for Output.
        other.pg_linear.exposure = .75
        grade.pg_linear.exposure = .25
        assert nodes._reset_controls(730, stack, "LINEAR")
        assert other.pg_linear.exposure == 0 and grade.pg_linear.exposure == .25
        assert stack.clip_negative and stack.compression_reach == .75
        assert nodes._reset_controls(730, stack, "OUTPUT")
        assert nodes._output_settings(stack) == nodes.OutputSettings()
        assert len(stack.pg_stack_entries) == 2 and stack.pg_active_index == 1
        assert all(not hasattr(entry.settings, "output")
                   for entry in nodes._settings_for_node(stack))
        second.enabled = False
        assert_settings(stack, None)
        assert not nodes._reset_controls(730, stack, "TONING")
        _check_resets(nodes, tree, local)
        _check_presentation(nodes, local)
    finally:
        for node in (stack, local, shared):
            tree.nodes.remove(node)
        for group in (grade, other):
            if group.users == 0:
                nodes.bpy.data.node_groups.remove(group)


def _check_pencils(nodes, tree, *targets):
    ui = nodes.vectorscope_ui
    window = nodes.bpy.context.window
    area = SimpleNamespace(type="NODE_EDITOR", as_pointer=lambda: 101)
    other = SimpleNamespace(type="NODE_EDITOR", as_pointer=lambda: 102)
    space = SimpleNamespace(edit_tree=tree)
    key = nodes.scope_editor.key(window, area)
    selected = targets[0]
    tree.nodes.active = selected
    selected.select = True
    with patch.dict(ui._editors, {key: nodes.scope_editor.Preferences()}), \
            patch.object(nodes, "_draw_bake_controls"):
        for editor in (area, other):
            context = SimpleNamespace(space_data=space, window=window, area=editor)
            for node in targets:
                layout = Layout()
                # Call the Python layout callback directly. The native RNA
                # method only accepts Blender's own Context and UILayout.
                type(node).draw_buttons(node, context, layout)
                assert layout.context["pg_gizmo_node"] == node
                ((_, op),) = [item for item in layout.operators
                              if item[0] == ui.PG_OT_toggle_vectorscope.bl_idname]
                active = editor is area and node == selected
                assert op.show_node == (not active)
                assert any(keywords.get("icon") == "GREASEPENCIL" and keywords["depress"] == active
                           for _, keywords, _ in layout.operator_options)


def _check_resets(nodes, tree, node):
    tree.nodes.active = node
    node.select = True
    context = SimpleNamespace(space_data=SimpleNamespace(edit_tree=tree), window=nodes.bpy.context.window)
    controls = {
        "LINEAR": {"exposure": 1., "source_x": .34, "source_y": .36,
                   **dict.fromkeys(nodes._LINEAR_FIELDS[3:], .25)},
        "WARP": {"warp_neutral_protection": .1, "warp_midpoint_density_3": .5},
        "TONE": {"toe_lift_ev": -.5, "white_contrast": .25},
        "TONING": {"toning_b_4": 1.},
        "APPEARANCE": {"saturation_stops": .375, "shadow_saturation": -.125},
        "OUTPUT": {"compression_enabled": False, "protection": .25, "compression_reach": .5,
                   "compression_density": -.25, "clip_negative": True},
    }
    fields = [name for changes in controls.values() for name in changes]
    defaults = {name: getattr(node, name) for name in fields}
    for changes in controls.values():
        for name, value in changes.items():
            setattr(node, name, value)
    expected = {name: getattr(node, name) for name in fields}
    for section, changes in controls.items():
        operator = SimpleNamespace(section=section)
        assert nodes.PG_OT_reset_section.execute(operator, context) == {"FINISHED"}
        expected.update((name, defaults[name]) for name in changes)
        assert {name: getattr(node, name) for name in fields} == expected, section


def _check_presentation(nodes, node):
    node.use_custom_color = True
    node.color = (.11, .22, .33)
    tint = tuple(node.color)
    layout = Layout()
    header = SimpleNamespace(layout=Mock())
    context = SimpleNamespace(space_data=SimpleNamespace(edit_tree=node.id_data))
    for mode, waiting in (("pending", False), ("preview", False), ("current", True)):
        nodes._apply_output_presentation(node, mode, None, waiting=waiting)
        nodes._draw_node_status(node, layout)
        assert node.use_custom_color and tuple(node.color) == tint
        assert not layout.labels
        assert nodes._pending_message(node)
        header.layout.reset_mock()
        nodes._draw_preview_clock(header, context)
        header.layout.label.assert_called_once_with(text="", icon="TIME")
    nodes._apply_output_presentation(node, "error", "Test error")
    nodes._draw_node_status(node, layout)
    assert layout.labels == [nodes._kernel_error_text(node)]
    assert tuple(node.color) != tint
    nodes._apply_output_presentation(node, "current", None, waiting=False)
    assert node.use_custom_color and tuple(node.color) == tint
    assert nodes._pending_message(node) is None
