"""Build-only fixed Color topology shared by Grade and Stack compute emission."""

from .color_graph import ColorGraph
from ..kernel.stage2_parameters import (
    COLOR_FLAGS_SLOT, WEB_FLAGS_SLOT, COLOR_SCALARS_SLOT,
    COLOR_ROLE_FIELDS,
    ADAPTANCE_ANCHORS_SLOT, ADAPTANCE_SUPPORT_SLOT,
)
from ..kernel.layouts import (
    ADAPTANCE_LOOKUP_CELLS, WEB_GRID_HEIGHT_CELLS, WEB_GRID_HUE_CELLS, WEB_GRID_ROW,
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
        return self.mul(table.cells, self.clamp(self.div(h, high)))

    def sample_field(self, table, coordinate, row, *, interpolation='Linear'):
        for role, name in COLOR_ROLE_FIELDS.items():
            if table is getattr(self.prepared.color, name):
                return self.parameters.sample_field(role, table, coordinate, row,
                                                    interpolation=interpolation)
        return super().sample_field(table, coordinate, row, interpolation=interpolation)

    def _chart_adaptance_rho(self, b, p):
        table = self.prepared.color.adaptance_table
        cells = ADAPTANCE_LOOKUP_CELLS
        x = self.mul(self.clamp(b, 0., 2./3.), 1.5 * cells)
        y = self.mul(self.clamp(p), cells)
        x0 = self.op('FLOOR', x)
        y0 = self.op('FLOOR', y)
        x1 = self.minimum(float(cells), self.add(x0, 1.))
        y1 = self.minimum(float(cells), self.add(y0, 1.))
        tx, ty = self.sub(x, x0), self.sub(y, y0)
        width = cells + 1

        def read(ix, iy):
            index = self.add(self.mul(iy, width), ix)
            packed_index = self.op('FLOOR', self.mul(.5, index))
            parity = self.op('FLOORED_MODULO', index, 2.)
            image_width = table.pixels.shape[1]
            segment = self.op('FLOOR', self.div(packed_index, image_width))
            local = self.sub(packed_index, self.mul(segment, image_width))
            sample = self.parameters.sample_field(
                'adaptance', table, local, segment, interpolation='Closest',
            )
            return self.select(self.lt(0., parity), sample[3], sample[2])

        lower_left, lower_right = read(x0, y0), read(x1, y0)
        upper_left, upper_right = read(x0, y1), read(x1, y1)
        lower = self.madd(tx, self.sub(lower_right, lower_left), lower_left)
        upper = self.madd(tx, self.sub(upper_right, upper_left), upper_left)
        return self.madd(ty, self.sub(upper, lower), lower)

    def _chart_web_value(self, table, height, angle, channel):
        """Bilinearly sample one packed Web chart channel."""
        x = self.mul(self.op('FLOORED_MODULO', angle, TAU), WEB_GRID_HUE_CELLS / TAU)
        y = self.mul(self.clamp(self.div(height, table.cells)), WEB_GRID_HEIGHT_CELLS)
        x0, y0 = self.op('FLOOR', x), self.op('FLOOR', y)
        x1 = self.minimum(float(WEB_GRID_HUE_CELLS), self.add(x0, 1.))
        y1 = self.minimum(float(WEB_GRID_HEIGHT_CELLS), self.add(y0, 1.))
        tx, ty = self.sub(x, x0), self.sub(y, y0)

        def read(ix, iy):
            sample = self.parameters.sample_field(
                'web', table, ix, self.add(float(WEB_GRID_ROW), iy),
                interpolation='Closest',
            )
            return sample[channel]

        lower_left, lower_right = read(x0, y0), read(x1, y0)
        upper_left, upper_right = read(x0, y1), read(x1, y1)
        lower = self.madd(tx, self.sub(lower_right, lower_left), lower_left)
        upper = self.madd(tx, self.sub(upper_right, upper_left), upper_left)
        return self.madd(ty, self.sub(upper, lower), lower)

    @property
    def _color_source_squares_safe(self):
        return False

    @property
    def _color_safe(self):
        return False

    def _color_bounded(self, *names, limit=2.**120):
        return False
