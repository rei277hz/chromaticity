"""Emit PG 0.1.4 Output after the open Grade or the entire Stack lookup."""
import math

from ..kernel import pg014_spec as spec
from ..kernel.grade_ui import OUTPUT_INPUTS
from ..kernel.output import capacity_pixels
from ..kernel.settings import OUTPUT_LIMITS, OutputSettings


def add_output_inputs(tree):
    defaults = OutputSettings()
    for field, name in OUTPUT_INPUTS.items():
        socket = tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value = OUTPUT_LIMITS.get(field, (0., 1.))
        socket.default_value = float(getattr(defaults, field))
        socket.hide_value = True


def _capacity(g, texel, hue, height):
    r = g.mul(spec.WHITE_RESPONSE, g.power(g.mul(.01, height), 1. / spec.GAMMA))
    d = g.sub(g.div(r, g.add(r, .5)), .5)
    a = g.abs(d)
    offset = g.minimum(g.mul(96., a), g.minimum(g.madd(32., a, 4.), g.madd(16., a, 8.)))
    y = g.madd(g.sign(d), offset, 16.)
    row = g.minimum(31., g.op("FLOOR", y))
    w = g.sub(y, row)
    primaries = g.vselect(w, texel(0, g.add(row, 1.))[0], texel(0, row)[0])
    red, green, blue = g.split(primaries)
    h = g.madd(360., g.lt(hue, red), hue)
    first, before_blue = g.lt(h, green), g.lt(h, blue)
    start = g.select(first, red, g.select(before_blue, green, blue))
    end = g.select(first, green, g.select(before_blue, blue, g.add(red, 360.)))
    sector = g.sub(2., g.add(first, before_blue))
    x = g.div(g.mul(32., g.sub(h, start)), g.sub(end, start))
    i = g.minimum(31., g.op("FLOOR", x))
    cell, upper_right = texel(g.madd(32., sector, g.add(i, 1.)), row)
    left, right, upper_left = g.split(cell)
    return g.div(r, g.select(g.sub(x, i), g.select(w, upper_right, right),
                             g.select(w, upper_left, left)))


def apply_output(g, opened, source, space, *, state=None):
    pixels = capacity_pixels(space)
    label = "Perceptual Grade Output capacity"
    image = g._packed_image(pixels, key="capacity", label=label)
    image["perceptual_grade_nodes_field_role"] = "capacity"

    def texel(x, y):
        return g.sample_texture(pixels, pixel_coordinates=(x, y), key="capacity",
                                interpolation="Closest", label=label)

    def matrix(vector, offset):
        red, green, blue = g.split(vector)
        return g.vadd(g.vadd(g.vscale(texel(offset, 0)[0], g.sub(red, green)),
                             g.vscale(texel(offset + 1, 0)[0], g.sub(blue, green))),
                      g.vscale(texel(offset + 2, 0)[0], green))

    controls = {key: source.outputs[name] for key, name in OUTPUT_INPUTS.items()}
    protection, coefficient = controls["protection"], controls["compression_coefficient"]
    slope = g.mul(4., controls["compression_density"])
    # Grade is already in the scene's JMh chart. Only the Stack arrives
    # here as interpolated RGB and needs the two extra scene transforms.
    q = g.encode_open_cones(matrix(opened, 97)) if state is None else state
    hue = g.mul(180. / math.pi, g.op("ARCTAN2", q.b, q.a))

    def capacity(height):
        return _capacity(g, texel, hue, height)

    c, base = q.chroma, capacity(g.abs(q.j))
    start = g.mul(protection, base)
    excess, width = g.maximum(0., g.sub(c, start)), g.mul(g.sub(1., protection), base)
    small = g.minimum(excess, width)
    t = g.power(g.div(small, g.maximum(excess, width)), spec.COMPRESSION_POWER)
    divisor = g.select(g.lt(width, excess), g.add(t, coefficient), g.madd(coefficient, t, 1.))
    target = g.add(start, g.div(small, g.power(divisor, 1. / spec.COMPRESSION_POWER)))
    # Partial compression can exceed capacity. Only Full guards roundoff at the boundary.
    out = g.select(g.lt(coefficient, 1.), target, g.minimum(target, base))
    delta = g.mul(g.div(g.sub(out, c), g.add(c, base)), g.div(base, g.add(out, base)))
    j = g.mul(q.j, g.power(2., g.mul(slope, delta)))
    # Native Math Divide gives zero at zero capacity. Compression at J = 0 maps to black.
    gain = g.mul(g.div(out, c), g.div(capacity(g.abs(j)), base))
    decoded = g.decode_chart(j, g.mul(q.a, gain), g.mul(q.b, gain), cones_only=state is None)
    active = g.mul(g.lt(0., coefficient), g.mul(g.lt(start, c), g.lt(out, c)))
    compressed = matrix(decoded.color, 100) if state is None else decoded.color
    mapped = g.vselect(active, compressed, opened)
    color = g.vselect(controls["clip_negative"], g.vop("MAXIMUM", mapped, (0.,)*3), mapped)
    dr, dg, db = g.split(g.vsub(color, opened))
    affected = g.lt(0., g.maximum(g.abs(dr), g.maximum(g.abs(dg), g.abs(db))))
    result = g.vselect(source.outputs["Affected Only"], g.vscale(color, affected), color)
    return g.vselect(g.mul(active, g.sub(1., decoded.valid)), (1., 0., 1.), result)
