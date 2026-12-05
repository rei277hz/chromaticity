"""Build-only fixed Color topology shared by Grade and Stack compute emission."""

from .color_graph import ColorGraph
from ..kernel.stage2_parameters import (
    COLOR_FLAGS_SLOT, WEB_FLAGS_SLOT, COLOR_SCALARS_SLOT,
    COLOR_ROLE_FIELDS,
    ADAPTANCE_ANCHORS_SLOT, ADAPTANCE_SUPPORT_SLOT,
)
from ..kernel.layouts import (
    ADAPTANCE_LOOKUP_CELLS, WEB_GRID_HEIGHT_CELLS, WEB_GRID_ROW,
)


TAU = 2. * 3.141592653589793


class ParameterColorGraph(ColorGraph):
    """Use runtime texels for authored choices; retain the canonical Color math.

    The composed adapter supplies ``parameters.sample(slot)`` and
    ``parameters.sample_field(role, table, coordinate, row)``. No emitter from
    this module is included in the extension package.
    """

    _color_full_topology = True

    @property
    def _color_energy_scale(self):
        # Compositor GPU Auto may transport node results through binary16.
        # Keep squared achromatic energy small while preserving J_A scale.
        return 4096.0 if self.tree.bl_idname == "CompositorNodeTree" else 1.0

    def _color_lanes(self, slot):
        color, alpha = self.parameters.sample(slot)
        return (*self.split(color), alpha)

    def _color_setting(self, name):
        index = {'adaptance_half_saturation': 1}[name]
        return self._color_lanes(COLOR_SCALARS_SLOT)[index]

    def _color_enabled(self, name):
        if name == 'active':
            return self._color_lanes(WEB_FLAGS_SLOT)[3]
        if name in ('adaptance', 'web'):
            return self._color_lanes(COLOR_FLAGS_SLOT)[
                ('adaptance', 'web').index(name) + 2
            ]
        return self._color_lanes(WEB_FLAGS_SLOT)[
            ('hue_degrees', 'log_chroma', 'log_scale').index(name)
        ]

    def _color_adaptance_controls(self):
        return (self._color_lanes(ADAPTANCE_ANCHORS_SLOT),
                self._color_lanes(ADAPTANCE_SUPPORT_SLOT))

    def _color_anchors(self):
        return self._color_lanes(ADAPTANCE_ANCHORS_SLOT)

    def _color_height(self, table, h):
        high = self._color_lanes(COLOR_SCALARS_SLOT)[2]
        if hasattr(self, "_emit"):
            return self.mul(table.cells, self.clamp(self.div(h, high)))

        if self.tree.bl_idname == "ShaderNodeTree":
            node = self.node("ShaderNodeMapRange", "Map color-table height")
            node.clamp = True
            self.connect(h, node.inputs["Value"])
            node.inputs["From Min"].default_value = 0.0
            self.connect(high, node.inputs["From Max"])
            node.inputs["To Min"].default_value = 0.0
            node.inputs["To Max"].default_value = float(table.cells)
            return node.outputs[0]

        ratio = self.node("ShaderNodeMath", "Clamp color-table height")
        ratio.operation = "DIVIDE"
        ratio.use_clamp = True
        self.connect(h, ratio.inputs[0])
        self.connect(high, ratio.inputs[1])
        return self.mul(ratio.outputs[0], table.cells)

    def sample_field(self, table, coordinate, row, *, interpolation='Linear'):
        for role, name in COLOR_ROLE_FIELDS.items():
            if table is getattr(self.prepared.color, name):
                return self.parameters.sample_field(role, table, coordinate, row,
                                                    interpolation=interpolation)
        return super().sample_field(table, coordinate, row, interpolation=interpolation)

    def _chart_adaptance_rho(self, b, p):
        # The live AUTO Compositor rounds image samples to binary16. Evaluate
        # the fit directly so that rounding cannot amplify the inverse error.
        if self.tree.bl_idname == "CompositorNodeTree":
            return super()._chart_adaptance_rho(b, p)

        from ..kernel.adaptance_lookup import rgba_grid
        from ..kernel.layouts import LAYOUT_SCHEMA

        pixels = rgba_grid()
        key = ('adaptance_inverse',)
        image = self._packed_image(
            pixels, key=key, label='Perceptual Grade Adaptance inverse',
        )
        image['perceptual_grade_nodes_field_role'] = 'adaptance_inverse'
        image['perceptual_grade_nodes_field_schema'] = LAYOUT_SCHEMA
        cells = ADAPTANCE_LOOKUP_CELLS
        x = self.mul(self.clamp(b, 0., 2./3.), 1.5 * cells)
        y = self.mul(self.clamp(p), cells)
        sampled, _alpha = self.sample_texture(
            pixels, key=key, interpolation='Linear',
            pixel_coordinates=(x, y), label='Perceptual Grade Adaptance inverse',
        )
        return self.split(sampled)[0]

    def _chart_web_value(self, table, field_coordinate, angle, channel):
        """Sample one packed Web chart channel from its physical image tail."""
        x = self.mul(self.op('FLOORED_MODULO', angle, TAU), table.segment_cells / TAU)
        position = self.mul(field_coordinate, WEB_GRID_HEIGHT_CELLS / table.cells)
        row = self.op('FLOOR', position)
        fraction = self.sub(position, row)
        first_row = WEB_GRID_ROW + channel * (WEB_GRID_HEIGHT_CELLS + 1)
        coefficients = self.sample_field(table, x, self.add(float(first_row), row))
        constant, linear, quadratic, cubic = coefficients
        return self.madd(fraction, self.madd(fraction, self.madd(fraction, cubic, quadratic),
                                             linear), constant)

    @property
    def _color_source_squares_safe(self):
        return False

    @property
    def _color_safe(self):
        return False

    def _color_bounded(self, *names, limit=2.**120):
        return False
