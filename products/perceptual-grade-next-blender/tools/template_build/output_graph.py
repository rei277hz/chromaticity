"""Forward RGB Output using private inputs on each consuming node."""
from ..kernel.grade_ui import OUTPUT_DEFAULTS, OUTPUT_INPUTS
from ..kernel.settings import OUTPUT_LIMITS


def add_output_inputs(tree):
    for field, name in OUTPUT_INPUTS.items():
        socket = tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value = OUTPUT_LIMITS.get(field, (0., 1.))
        socket.default_value = float(OUTPUT_DEFAULTS[field])
        socket.hide_value = True


def _channels(g, opened, peak, controls):
    """Apply all three quadratic shoulders with one vector expression.

    Blender Vector Math division returns zero on a zero denominator. The
    join is zero when either shoulder width vanishes, including when both
    vanish. Clamping before division bounds the ratio even at a tiny peak.
    """
    zero, one = (0.,)*3, (1.,)*3
    threshold = g.vector(tuple(controls[hue + "_threshold"] for hue in ("cyan", "magenta", "yellow")))
    width = g.vsub(one, threshold)
    reach = g.sub(controls["shared_limit"], 1.)
    join = g.vdiv(g.vscale(width, g.mul(.5, reach)), g.vadd(width, g.vector((reach,)*3)))
    positive = g.vop("MAXIMUM", opened, zero)
    # A clamped Mix factor chooses the positive or negative half-width.
    # At zero either width gives t = 1, including a zero-width hard join.
    side = g.vselect_components(g.vop("SIGN", opened), width, g.vector((reach,)*3))
    span = g.vscale(side, peak)
    distance = g.vop("MINIMUM", g.vop("ABSOLUTE", opened), span)
    t = g.vsub(one, g.vdiv(distance, span))
    return g.vadd(positive, g.vscale(g.vmul(join, g.vmul(t, t)), peak))


def apply_output(g, opened, source):
    controls = {key: source.outputs[name] for key, name in OUTPUT_INPUTS.items()}
    rgb = g.split(opened)
    peak = g.maximum(0., g.maximum(rgb[0], g.maximum(rgb[1], rgb[2])))
    mapped = _channels(g, opened, peak, controls)
    dr, dg, db = g.split(g.vsub(mapped, opened))
    affected = g.lt(0., g.maximum(g.abs(dr), g.maximum(g.abs(dg), g.abs(db))))
    color = g.vselect(controls["limit_to_gamut"], mapped, opened)
    return g.vselect(source.outputs["Affected Only"], g.vscale(color, affected), color)
