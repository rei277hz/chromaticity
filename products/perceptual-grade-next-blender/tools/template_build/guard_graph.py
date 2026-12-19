"""Native H-K export repair and horizontal working-space gamut limiter."""
from dataclasses import dataclass
from functools import cached_property
import math
from typing import Optional
from ..kernel.boundary import (
    CAPACITY_HUE_COUNT, CAPACITY_J_COUNT, LOG_SATURATION_MIN,
    LOG_SATURATION_MAX, prepare_boundary,
)
from ..kernel.stage2_bindings import (
    TEMPLATE_IMAGE_ROLE, TEMPLATE_IMAGE_ROLE_CAPACITY,
)
from ..color_core.output_capacity import (
    BOUNDARY_MARGIN, CAPACITY_INSET_CODES, CREASE_SMOOTHING, LOOKUP_SAFETY_SCALE,
)
from ..kernel.boundary import MAXIMUM as OUTPUT_MAXIMUM


@dataclass(frozen=True)
class GuardedSockets:
    graph: object
    H: object
    a: object
    b: object
    energy: object
    reference_energy: object
    saturated: object = 0.
    chroma_value: Optional[object] = None
    ja_value: Optional[object] = None

    @cached_property
    def chroma(self): return self.chroma_value if self.chroma_value is not None else self.graph.hypot(self.a,self.b)
    @cached_property
    def J_A(self):
        g = self.graph
        if self.ja_value is not None:
            return self.ja_value
        return g.mul(
            self.graph.mul(self.graph.sign(self.energy), self.graph.sqrt(self.graph.abs(self.energy))),
            math.sqrt(getattr(self.graph, '_color_energy_scale', 1.)))
    @cached_property
    def q(self): return self.graph.vector((self.H,self.a,self.b))


def hk_guard(g,state):
    """One export repair, retaining the frozen post-Tone signed energy."""
    if state.graph is not g: raise ValueError('Guard sockets belong to another Graph')
    h,a,b,e,e0=state.H,state.a,state.b,state.energy,state.reference_energy
    flag=getattr(state,'saturated',0.)
    c=state.chroma if hasattr(state,"chroma") else g.hypot(a,b)
    energy_scale=getattr(g,'_color_energy_scale',1.)
    root_scale=math.sqrt(energy_scale)
    if energy_scale != 1.:
        h=g.div(h,root_scale)
        c=g.div(c,energy_scale)
    known=hasattr(state,"source_chroma")
    safe=known and g._color_bounded("H",limit=2.**60)
    x,x_flag=(g.mul(h,h),0.) if safe else g.saturate(g.mul(h,h))
    base=g.mul(math.sqrt(66),g.sqrt(c))
    u=(g.div(state.offset,root_scale) if hasattr(state,"offset") and energy_scale != 1.
       else state.offset if hasattr(state,"offset")
       else g.div(e,g.add(g.hypot(g.sqrt(g.abs(e)),base),base)))
    absolute=g.abs(u);twice_base=g.mul(2,base)
    ratio=g.div(g.sub(twice_base,absolute),g.add(twice_base,absolute))
    d=g.select(g.lt(e,0),g.mul(e,ratio),e)
    ref=g.maximum(0,e0);low=g.minimum(ref,x);high=g.maximum(ref,x)
    delta=g.div(low,g.add(1,g.div(low,high)))
    active=g.mul(g.sub(1,g.lt(h,0)),g.lt(d,delta))
    v=g.div(delta,g.add(delta,g.maximum(0,g.sub(delta,d))))
    w=g.sub(1,v)
    denominator=g.sqrt(g.sqrt(g.madd(v,v,g.mul(w,g.madd(4,v,g.mul(10,w))))))
    repaired=g.div(g.mul(delta,g.sqrt(v)),denominator)
    z=g.maximum(0,g.sub(repaired,d));allocation=g.mul(.44,x)
    twice=g.mul(2,allocation)
    bounded=known and g._color_bounded('H',limit=2.**28) and g._color_bounded('energy','C',limit=2.**58)
    if bounded:
        norm=g.sqrt(g.madd(twice,twice,g.mul(z,z)))
    else:
        scale=g.maximum(twice,z)
        xn,zn=g.div(twice,scale),g.div(z,scale)
        norm=g.mul(scale,g.sqrt(g.madd(xn,xn,g.mul(zn,zn))))
    lift=g.mul(allocation,g.div(z,norm))
    new_x,new_flag=(g.add(x,lift),0.) if safe else g.saturate(g.add(x,lift))
    flag=g.maximum(flag,g.mul(active,g.maximum(x_flag,new_flag)))
    new_c=g.minimum(c,g.maximum(0,g.div(g.sub(new_x,repaired),66)))
    gain=g.select(active,g.div(new_c,c),1.)
    return GuardedSockets(g,g.select(active,g.mul(g.sqrt(new_x),root_scale),state.H),
                          g.mul(a,gain),g.mul(b,gain),g.select(active,repaired,e),e0,flag,
                          g.mul(g.select(active,new_c,c),energy_scale),
                          g.select(active,g.mul(g.sqrt(repaired),root_scale),state.J_A))


def _boundary(g):
    data = getattr(g.prepared, 'boundary', None)
    if data is None:
        data = prepare_boundary(g.prepared.fl, g.prepared.aw, g.prepared.gamma)
        g.cache['prepared_boundary'] = data
    return data


def _capacity(g, height, hue, space_index, data):
    """Sample the four wrapped hue columns of the working-space capacity atlas."""
    pixels = data.atlas_pixels
    j_count, hue_count = CAPACITY_J_COUNT, CAPACITY_HUE_COUNT
    key = 'output_capacity'
    row = g.clamp(g.madd(j_count / data.white, g.abs(height), -.5), 0., j_count - 1.)
    lower = g.minimum(j_count - 2., g.op('FLOOR', row))
    fraction = g.sub(row, lower)
    base = g.madd(space_index, j_count, lower)
    position = g.mul(hue_count / (2. * math.pi), hue)
    left_column = g.op('FLOOR', position)

    def sample(column, y):
        color, _ = g.sample_texture(
            pixels, pixel_coordinates=(column, y), key=key,
            interpolation='Closest', label='Working-space gamut capacity',
        )
        return g.split(color)[0]

    def column(offset):
        x = g.op('FLOORED_MODULO', g.add(left_column, offset), hue_count)
        return g._texture_mix(fraction, sample(x, base), sample(x, g.add(base, 1.)))

    def decode(log_value):
        inset = CAPACITY_INSET_CODES * (LOG_SATURATION_MAX - LOG_SATURATION_MIN) / 65535.
        return g.power(2., g.maximum(LOG_SATURATION_MIN, g.sub(log_value, inset)))

    previous, left, right, following = (column(offset) for offset in (-1., 0., 1., 2.))
    image = g.cache[('packed_image', key)]
    image[TEMPLATE_IMAGE_ROLE] = TEMPLATE_IMAGE_ROLE_CAPACITY
    value = decode(g._texture_mix(g.sub(position, left_column), left, right))
    left_value, right_value = decode(left), decode(right)
    minimum = g.minimum(left_value, right_value)
    width = g.mul(CREASE_SMOOTHING, g.maximum(minimum, 1.e-12))
    difference = g.abs(g.sub(left_value, right_value))
    blend = g.clamp(g.div(g.sub(width, difference), width))
    smooth = g.sub(minimum, g.mul(g.power(blend, 3.), g.div(width, 6.)))
    valley = g.sub(1., g.maximum(g.lt(previous, left), g.lt(following, right)))
    active = g.mul(valley, g.lt(difference, width))
    return g.mul(g.abs(height), g.select(active, g.minimum(value, smooth), value))


def _repair(g, trial, neutral):
    """One secant step toward the neutral at the same lightness."""
    scale = trial.valid
    for rgb, gray in zip(g.split(trial.color), g.split(neutral)):
        delta = g.sub(rgb, gray)
        low = g.mul(g.lt(rgb, 0.), g.lt(delta, 0.))
        high = g.mul(g.lt(OUTPUT_MAXIMUM, rgb), g.lt(0., delta))
        target = g.select(low, BOUNDARY_MARGIN, OUTPUT_MAXIMUM - BOUNDARY_MARGIN)
        ratio = g.div(g.sub(target, gray), delta)
        scale = g.minimum(scale, g.select(g.maximum(low, high), ratio, 1.))
    return g.clamp(g.select(g.lt(scale, 1.), g.mul(scale, LOOKUP_SAFETY_SCALE), scale))


def output_guard(g, state, limit, space_index, magenta_yellow, cyan_rolloff, source, identity, affected_only=0.):
    """Limit final chroma horizontally and expose its pixels over black on demand."""
    if state.graph is not g:
        raise ValueError('Guard sockets belong to another graph')
    from .graph import DecodeSockets

    j, a, b, chroma = state.J_A, state.a, state.b, state.chroma
    data = _boundary(g)
    chromatic = g.lt(0., chroma)
    hue = g.op('ARCTAN2', b, g.select(chromatic, a, 1.))
    capacity = _capacity(g, j, hue, space_index, data)
    safe_chroma = g.maximum(chroma, 1e-8)
    boundary = g.decode_coordinates(
        j, g.div(g.mul(a, capacity), safe_chroma),
        g.div(g.mul(b, capacity), safe_chroma))
    boundary_rgb = g.split(boundary.color)
    brightest = g.maximum(boundary_rgb[0], g.maximum(boundary_rgb[1], boundary_rgb[2]))
    deficits = tuple(g.maximum(0., g.sub(brightest, channel)) for channel in boundary_rgb)
    largest = g.maximum(deficits[0], g.maximum(deficits[1], deficits[2]))
    normalized = tuple(g.div(value, g.maximum(largest, 1e-8)) for value in deficits)
    fourth = tuple(g.power(value, 4.) for value in normalized)
    total_weight = g.maximum(1e-8, g.add(fourth[0], g.add(fourth[1], fourth[2])))
    equal = g.lt(largest, 1e-8)
    weights = tuple(g.select(equal, 1. / 3., g.div(value, total_weight)) for value in fourth)
    mt, ml, yt, yl = magenta_yellow
    ct, cl, rolloff = cyan_rolloff[:3]
    threshold_offset = g.add(
        g.add(g.mul(weights[0], g.sub(1., ct)), g.mul(weights[1], g.sub(1., mt))),
        g.mul(weights[2], g.sub(1., yt)),
    )
    limit_offset = g.add(
        g.add(g.mul(weights[0], g.sub(cl, 1.)), g.mul(weights[1], g.sub(ml, 1.))),
        g.mul(weights[2], g.sub(yl, 1.)),
    )
    threshold = g.sub(1., threshold_offset)
    output_limit = g.add(1., limit_offset)
    ratio = g.div(chroma, g.maximum(capacity, 1e-8))
    soft_active = g.mul(g.lt(1., output_limit),
                        g.mul(g.lt(threshold, 1.), g.lt(threshold, ratio)))
    width = g.maximum(g.sub(1., threshold), 1e-8)
    span = g.maximum(g.sub(output_limit, threshold), 1e-8)
    coefficient = g.sub(1., g.power(g.div(width, span), rolloff))
    shoulder_input = g.minimum(ratio, output_limit)
    excess = g.div(g.maximum(g.sub(shoulder_input, threshold), 0.), width)
    shoulder = g.div(g.sub(shoulder_input, threshold),
                     g.power(g.add(1., g.mul(coefficient, g.power(excess, rolloff))),
                             g.div(1., rolloff)))
    soft_ratio = g.select(g.lt(output_limit, ratio), 1.,
                          g.minimum(1., g.add(threshold, shoulder)))
    soft_radius = g.minimum(chroma, g.mul(capacity, soft_ratio))
    hard_radius = g.minimum(chroma, capacity)
    radius = g.select(soft_active, soft_radius, hard_radius)
    gain = g.div(radius, safe_chroma)
    trial = g.decode_coordinates(j, g.mul(a, gain), g.mul(b, gain))
    neutral = g.decode_coordinates(j, 0., 0.)
    repaired = g.mul(radius, _repair(g, trial, neutral.color))
    reduce = g.lt(repaired, chroma)
    limited_gain = g.div(repaired, safe_chroma)
    raw = g.decode_coordinates(j, a, b)
    limited = g.decode_coordinates(j, g.mul(a, limited_gain), g.mul(b, limited_gain))
    # Stack LUT output and identity Grades already have exact working RGB.
    # Use that for open output, including negative and above-white channels.
    opened = g.vselect(identity, source, raw.color)
    lower_endpoint = g.sub(1., g.lt(0., j))
    upper_endpoint = g.sub(1., g.lt(j, data.white))
    endpoint = g.maximum(lower_endpoint, upper_endpoint)
    trial_color = g.vselect(reduce, limited.color, opened)
    # The secant correction can still round a face slightly outside the cube.
    bounded = g.vector(tuple(g.clamp(x, 0., OUTPUT_MAXIMUM) for x in g.split(trial_color)))
    limited_color = g.vselect(
        lower_endpoint, (0., 0., 0.),
        g.vselect(upper_endpoint, (OUTPUT_MAXIMUM,) * 3, bounded),
    )
    source_rgb = g.split(source)
    source_legal = g.sub(1., g.maximum(
        g.maximum(g.lt(source_rgb[0], 0.), g.lt(source_rgb[1], 0.)),
        g.maximum(g.lt(source_rgb[2], 0.), g.maximum(
            g.maximum(g.lt(OUTPUT_MAXIMUM, source_rgb[0]),
                      g.lt(OUTPUT_MAXIMUM, source_rgb[1])),
            g.lt(OUTPUT_MAXIMUM, source_rgb[2]),
        )),
    ))
    preserve = g.mul(g.mul(identity, source_legal), g.sub(1., soft_active))
    limited_color = g.vselect(preserve, source, limited_color)
    # Use the same mask as PreparedGrade._limit, regardless of the switch.
    dr, dg, db = g.split(g.vsub(limited_color, opened))
    affected = g.lt(0., g.maximum(g.abs(dr), g.maximum(g.abs(dg), g.abs(db))))
    color = g.vselect(limit, limited_color, opened)
    clipped_view = g.vscale(color, affected)
    selected = g.vselect(affected_only, clipped_view, color)
    enabled = g.mul(limit, g.maximum(reduce, endpoint))
    limited_valid = g.select(endpoint, 1., limited.valid)
    limited_margin = g.select(endpoint, 400., limited.pole_margin)
    valid = g.select(enabled, limited_valid, raw.valid)
    margin = g.select(enabled, limited_margin, raw.pole_margin)
    return DecodeSockets(selected, valid, margin, getattr(state, 'saturated', 0.))
