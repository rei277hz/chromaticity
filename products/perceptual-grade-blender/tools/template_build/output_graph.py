"""Emit PG 0.1 Output after the open Grade or the entire Stack lookup."""
import math

from ..kernel import pg01_spec as spec
from ..kernel.grade_ui import OUTPUT_DEFAULTS, OUTPUT_INPUTS
from ..kernel.output import capacity_pixels
from ..kernel.settings import OUTPUT_LIMITS


def add_output_inputs(tree):
    for field, name in OUTPUT_INPUTS.items():
        socket = tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value = OUTPUT_LIMITS.get(field, (0., 1.))
        socket.default_value = float(OUTPUT_DEFAULTS[field])
        socket.hide_value = True


def _capacity(g, texel, hue, height):
    r = g.mul(spec.AW / 3.05, g.power(g.mul(.01, height), 1. / spec.GAMMA))
    d = g.sub(g.div(r, g.add(r, 200.)), .5)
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


def _position(g, capacity, jb, cb, slope, p, c, out):
    """Select a cell of the fixed 64-interval ray, then interpolate once."""
    target = g.div(out, g.add(out, cb))
    outside = g.lt(cb, out)
    start = g.mul(.5, outside)
    end = g.select(outside, p, g.minimum(.5, p))
    width = g.mul(1. / spec.RAY_STEPS, g.sub(end, start))
    index, left = 0., start
    right = g.select(g.lt(end, p), .5, g.div(c, g.add(c, cb)))
    for stride in (32, 16, 8, 4, 2, 1):
        mid = g.add(index, stride)
        t = g.madd(width, mid, start)
        height = g.mul(jb, g.power(2., g.mul(slope, g.sub(t, .5))))
        a = g.mul(t, capacity(height))
        value = g.div(a, g.madd(g.sub(1., t), cb, a))
        below = g.lt(value, target)
        index = g.select(below, mid, index)
        left, right = g.select(below, value, left), g.select(below, right, value)
    fraction = g.select(g.lt(left, right), g.div(g.sub(target, left), g.sub(right, left)), 1.)
    return g.clamp(g.madd(width, g.add(index, fraction), start), start, end)


def apply_output(g, opened, source, space):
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
    strength, knee = controls["compression_strength"], controls["compression_knee"]
    slope = g.mul(4., controls["compression_density"])
    q = g.encode_open_cones(matrix(opened, 97))
    hue = g.mul(180. / math.pi, g.op("ARCTAN2", q.b, q.a))

    def capacity(height):
        return _capacity(g, texel, hue, height)

    c, height = g.hypot(q.a, q.b), g.abs(q.J_A)
    p = g.div(c, g.add(c, capacity(height)))
    jb = g.mul(height, g.power(2., g.mul(slope, g.sub(.5, p))))
    cb = capacity(jb)
    start = g.mul(knee, cb)
    excess, width = g.maximum(0., g.sub(c, start)), g.mul(g.sub(1., knee), cb)
    small = g.minimum(excess, width)
    root = g.add(1., g.sqrt(g.div(small, g.maximum(excess, width))))
    target = g.minimum(cb, g.add(start, g.div(small, g.mul(root, root))))
    out = g.select(strength, target, c)
    t = _position(g, capacity, jb, cb, slope, p, c, out)
    ja = g.mul(q.J_A, g.power(2., g.mul(slope, g.sub(t, p))))
    gain = g.div(out, c)
    decoded = g.decode_chart(ja, g.mul(q.a, gain), g.mul(q.b, gain), cones_only=True)
    active = g.mul(g.lt(0., strength), g.mul(g.lt(start, c), g.lt(out, c)))
    compressed = matrix(decoded.color, 100)
    mapped = g.vselect(active, compressed, opened)
    color = g.vselect(controls["clip_negative"], g.vop("MAXIMUM", mapped, (0.,)*3), mapped)
    dr, dg, db = g.split(g.vsub(color, opened))
    affected = g.lt(0., g.maximum(g.abs(dr), g.maximum(g.abs(dg), g.abs(db))))
    result = g.vselect(source.outputs["Affected Only"], g.vscale(color, affected), color)
    return g.vselect(g.mul(active, g.sub(1., decoded.valid)), (1., 0., 1.), result)
