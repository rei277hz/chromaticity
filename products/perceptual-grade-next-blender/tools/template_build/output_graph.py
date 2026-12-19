"""Forward RGB Output using private inputs on each consuming node."""
from ..kernel.grade_ui import OUTPUT_DEFAULTS, OUTPUT_INPUTS
from ..kernel.settings import OUTPUT_LIMITS


def add_output_inputs(tree):
    for field, name in OUTPUT_INPUTS.items():
        socket = tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.min_value, socket.max_value = OUTPUT_LIMITS.get(field, (0., 1.))
        socket.default_value = float(OUTPUT_DEFAULTS[field])
        socket.hide_value = True


def _channel(g, c, peak, threshold, limit, power):
    width = g.sub(1., threshold)
    reach = g.sub(limit, 1.)
    soft = g.mul(g.lt(0., width), g.lt(0., reach))
    interior = g.mul(g.lt(c, g.mul(peak, width)), g.lt(g.mul(peak, g.sub(1., limit)), c))
    active = g.mul(soft, interior)
    # Inactive nodes execute too. Keep divisions and fractional powers in domain.
    w = g.select(active, width, 1.)
    ratio = g.div(g.select(active, c, 0.), g.select(active, peak, 1.))
    excess = g.maximum(0., g.sub(w, ratio))
    k = g.sub(1., g.power(g.div(w, g.add(w, reach)), power))
    shoulder = g.div(excess, g.power(
        g.add(1., g.mul(k, g.power(g.div(excess, w), power))), g.div(1., power)))
    hard = g.maximum(c, 0.)
    return g.select(active, g.maximum(hard, g.mul(peak, g.sub(w, shoulder))), hard)


def apply_output(g, opened, source):
    controls = {key: source.outputs[name] for key, name in OUTPUT_INPUTS.items()}
    rgb = g.split(opened)
    peak = g.maximum(0., g.maximum(rgb[0], g.maximum(rgb[1], rgb[2])))
    mapped = g.vector(tuple(
        _channel(g, channel, peak, controls[hue + "_threshold"],
                 controls[hue + "_limit"], controls["roll_off"])
        for channel, hue in zip(rgb, ("cyan", "magenta", "yellow"))
    ))
    dr, dg, db = g.split(g.vsub(mapped, opened))
    affected = g.lt(0., g.maximum(g.abs(dr), g.maximum(g.abs(dg), g.abs(db))))
    color = g.vselect(controls["limit_to_gamut"], mapped, opened)
    return g.vselect(source.outputs["Affected Only"], g.vscale(color, affected), color)
