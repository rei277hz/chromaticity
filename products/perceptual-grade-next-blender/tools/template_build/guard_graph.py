"""Native H-K export repair and actual-decoder AP1 boundary projection."""
from dataclasses import dataclass, replace
from functools import cached_property
import math
from typing import Optional
from ..kernel.boundary import P, INVERSE, prepare_boundary
from ..kernel.stage2_bindings import TEMPLATE_IMAGE_ROLE, TEMPLATE_IMAGE_ROLE_BOUNDARY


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


@dataclass(frozen=True)
class GuardResult:
    color: object
    valid: object
    pole_margin: object
    saturated: object
    native_color: object
    radius: object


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
    data=g.cache.get('prepared_boundary')
    if data is None:
        data=getattr(g.prepared,'boundary',None)
        if data is None: data=prepare_boundary(g.prepared.fl,g.prepared.aw,g.prepared.gamma)
        g.cache['prepared_boundary']=data
    return data


def _native(g,vector,matrix):
    red,green,blue=g.split(vector)
    a=g.vscale(tuple(matrix[:,0]),g.sub(red,green))
    b=g.vscale(tuple(matrix[:,2]),g.sub(blue,green))
    return g.vadd(g.vadd(a,b),g.vector((green,)*3))


def _linear_map(g,vector,matrix):
    """Apply the fixed output conversion as three row dot products."""
    return g.matrix(vector, matrix)


def _legal(g,vector):
    r,gc,b=g.split(vector)
    low=g.minimum(r,g.minimum(gc,b));high=g.maximum(r,g.maximum(gc,b))
    return g.mul(g.sub(1,g.lt(low,0)),g.sub(1,g.lt(1024,high)))


def _inverse_vector(g,responses):
    """Finite operand bounds protect unused trials; never clip output RGB."""
    absolute=g.vop('MINIMUM',g.vop('ABSOLUTE',responses),(399.999969482421875,)*3)
    p=g.vdiv(g.vscale(absolute,27.13),g.vsub((400.,)*3,absolute))
    value=g.vscale(g.vop('POWER',p,(P,)*3),1/g.prepared.fl)
    return g.vmul(g.vop('SIGN',responses),value)


def output_guard(g,state):
    """Preserve legal raw decodes; otherwise project at fixed J_A and hue."""
    if state.graph is not g: raise ValueError('Guard sockets belong to another Graph')
    data=_boundary(g)
    j=state.J_A
    bounded=g.clamp(j,0.,data.white)
    t=g.power(g.div(bounded,data.white),1/g.prepared.gamma)
    # Preserve the small distance to white without squaring J_A in a
    # half-precision compositor carrier.
    hi=float(data.pixels.dtype.type(data.white));lo=data.white-hi
    delta_j=g.clamp(g.add(g.div(g.sub(hi,bounded),data.white),lo/data.white))
    deficit=g.mul(delta_j,g.sub(2.,delta_j))
    return _output_projection(g,state,data,t,deficit,j,data.white)


def returned_appearance(g, result):
    """Encode the actual AP1 guard result, including its endpoint and fallback colors."""
    # The AP1/cone basis preserves equal channels in both directions.
    return g.encode_cones(_native(g, result.native_color, _boundary(g).inverse))


def _retained_tone_responses(g,tone):
    """Retain the raw basis only when Color and H-K are semantic identities."""
    # Without authored Color changes, nonnegative post-Tone energy never
    # invokes H-K: its threshold is E*H²/(E+H²) <= E. Negative H independently
    # disables repair. Test signed coordinates, never rounded energy equality.
    active=g.maximum(g._color_enabled('adaptance'),g._color_enabled('web'))
    repair_possible=g.mul(g.lt(tone.J_A,0.),g.sub(1.,g.lt(tone.H,0.)))
    retain=g.mul(g.sub(1.,active),g.sub(1.,repair_possible))
    from .graph import INVERSE_OPPONENT
    raw=g.vector((tone.achromatic,tone.raw_a,tone.raw_b))
    return retain,tuple(g.dot(raw,row) for row in INVERSE_OPPONENT)


def retain_legal_reset(g, result, source, cones, flags=None):
    """Keep the original scene sample when the identity Grade exports it unchanged."""
    if flags is not None:
        reset, native_space = flags
    elif g.parameters is None:
        if not g.prepared.identity_grade:
            return result
        reset, native_space = True, g.prepared.space == 'ACEScg'
    else:
        from ..kernel.stage2_parameters import GRADE_FLAGS_SLOT
        reset = g.split(g.parameters.sample(GRADE_FLAGS_SLOT)[0])[2]
        native_space = g.parameters.sample(GRADE_FLAGS_SLOT)[1]
    data = _boundary(g)
    # Use the neutral-preserving conversion used by the native decoder. Three
    # independent row dots can tint an equal-channel sample after float32
    # rounding and incorrectly reject an otherwise legal reset.
    converted = _native(g, cones, data.matrix)
    native = g.vselect(native_space, source, converted)
    # A reset must preserve every legal input, including colored cube faces
    # whose achromatic coordinate reaches an endpoint. The regular projection
    # path intentionally maps those endpoints to neutral black or white.
    retain = g.mul(reset, _legal(g, native))
    return replace(result, color=g.vselect(retain, source, result.color))


def compositor_stage2_output_guard(g,state,*,source=None,retained_tone=None,source_cones=None):
    """Project the scaled Stage 3 carrier through signed J_A.

    Interactive GPU compositing can materialize any shared arithmetic result
    in a half-float image. Stage 3 carries energy divided by a fixed scale;
    J_A and its distance to white avoid reconstructing an unscaled energy
    image during projection. Reject observed nonfinite source/state/output;
    finite saturation remains a separate representational diagnostic.
    """
    if state.graph is not g: raise ValueError('Guard sockets belong to another Graph')
    data=_boundary(g)
    j=state.J_A
    bounded=g.clamp(j,0.,data.white)
    t=g.power(g.div(bounded,data.white),1/g.prepared.gamma)
    # Compensate the float32 white constant before forming the bounded
    # energy deficit: 1-(J_A/J_white)^2 = delta_j*(2-delta_j).
    hi=float(data.pixels.dtype.type(data.white));lo=data.white-hi
    delta_j=g.clamp(g.add(g.div(g.sub(hi,bounded),data.white),lo/data.white))
    deficit=g.mul(delta_j,g.sub(2.,delta_j))
    # Identity paths avoid a second rounded power and hue reconstruction in
    # the compositor's half-image carriers; legality and projection still run.
    direct_responses=(None if retained_tone is None
                      else _retained_tone_responses(g,retained_tone))
    result=_output_projection(g,state,data,t,deficit,j,data.white,
                              retained_responses=direct_responses)
    if source_cones is not None:
        result = retain_legal_reset(g, result, source, source_cones)
    from .compositor_output import finite_color
    observed=(state.H,state.a,state.b,state.chroma,state.energy,state.reference_energy)
    if source is not None:
        observed=(*observed,*g.split(source))
    color,valid=finite_color(g,result.color,observed=observed,valid=result.valid)
    return replace(result,color=color,valid=valid)


def _output_projection(g,state,data,t,deficit,endpoint,white_point,*,retained_responses=None):
    """Shared actual-decoder projection from bounded solver coordinates."""
    rw=data.response_white
    small=g.minimum(.1,deficit)
    exponent=1/(2*g.prepared.gamma)
    poly=g.madd(exponent*(exponent-1)*(exponent-2)*(exponent-3)*(exponent-4)/120,small,-exponent*(exponent-1)*(exponent-2)*(exponent-3)/24)
    poly=g.madd(poly,small,exponent*(exponent-1)*(exponent-2)/6)
    poly=g.madd(poly,small,-exponent*(exponent-1)/2)
    poly=g.madd(poly,small,exponent)
    physical_delta=g.select(g.lt(deficit,.1),g.mul(small,poly),g.sub(1,t))
    # A GPU power can round t by multiple ulps near white. Carry the stable
    # energy-derived deficit into the solver too, rather than amplifying that
    # error through 1-t. The fifth-order remainder at deficit=.1 is <2.2e-8.
    t=g.select(g.lt(deficit,.1),g.sub(1,physical_delta),t)
    # Solver inputs include limiting geometry at both tips. Endpoint policy
    # still uses the original signed coordinate rather than this solver clamp.
    ts=g.clamp(t,0.,1.)
    chroma=state.chroma if hasattr(state,"chroma") else g.hypot(state.a,state.b)
    ca,sa=g.div(state.a,chroma),g.div(state.b,chroma)
    polynomial=g.madd(g.madd(g.madd(g.madd(.2312,ca,-.5388),ca,-.2828),ca,.3459),ca,1.0547)
    quadrature=g.madd(g.madd(g.madd(.0768,ca,.154),ca,-.1),ca,-.186)
    ecc=g.madd(sa,quadrature,polynomial)
    factor=g.div(g.prepared.aw,g.mul(1204,ecc))
    direction_vector=g.vscale(g.vadd(g.vscale(tuple(INVERSE[:,1]),ca),g.vscale(tuple(INVERSE[:,2]),sa)),factor)
    direction=g.split(direction_vector)
    neutral=g.mul(rw,t)
    direct_responses=tuple(g.madd(chroma,d,neutral) for d in direction)
    if retained_responses is not None:
        retain,responses=retained_responses
        direct_responses=tuple(g.select(retain,raw,reconstructed)
                               for raw,reconstructed in zip(responses,direct_responses))
    max_response=g.maximum(g.abs(direct_responses[0]),g.maximum(g.abs(direct_responses[1]),g.abs(direct_responses[2])))
    direct_cones=_inverse_vector(g,g.vector(direct_responses))
    direct_native=_native(g,direct_cones,data.matrix)
    legal=g.mul(g.lt(max_response,400),_legal(g,direct_native))
    hue=g.op('ARCTAN2',sa,ca)
    hue=g.sub(g.div(hue,2*math.pi),g.op('FLOOR',g.div(hue,2*math.pi)))
    height,width,_=data.pixels.shape
    split=data.seed_split
    row=g.add(g.mul(data.seed_low_cells/split,g.minimum(ts,split)),g.mul(data.seed_high_cells/(1-split),g.maximum(0,g.sub(ts,split))))
    coordinates=({'pixel_coordinates':(g.mul(width-1,hue),row)}
                 if g.tree.bl_idname=='ShaderNodeTree' else
                 {'u':g.madd((width-1)/width,hue,.5/width),'v':g.madd(1/height,row,.5/height)})
    faces,_=g.sample_texture(data.pixels,**coordinates,key='output_boundary_seed',
        interpolation='Linear',label='AP1 boundary root seed')
    image=g.cache[('packed_image','output_boundary_seed')]
    image[TEMPLATE_IMAGE_ROLE]=TEMPLATE_IMAGE_ROLE_BOUNDARY
    limits=g.split(faces)
    normalized_radius=g.minimum(limits[0],g.minimum(limits[1],limits[2]))
    radius=g.minimum(chroma,g.mul(normalized_radius,g.mul(rw,g.mul(t,physical_delta))))
    final_responses=tuple(g.madd(radius,d,neutral) for d in direction)
    responses=g.vector(final_responses)
    cones=_inverse_vector(g,responses)
    projected=_native(g,cones,data.matrix)
    # Intersect the actual decoder's tangent at the sampled radius with all
    # three cube faces. The common derivative factor P cancels.
    denominator=g.vmul(responses,g.vsub((1.,)*3,g.vscale(g.vop('ABSOLUTE',responses),1./400)))
    slope=_native(g,g.vmul(direction_vector,g.vdiv(cones,denominator)),data.matrix)
    faces=g.vscale(g.vop('MAXIMUM',g.vop('SIGN',slope),(0.,)*3),1024.)
    # A zero derivative never intersects a face. Blender's vector divide
    # returns zero at such a denominator, which would win the minimum.
    distances=g.split(g.vdiv(g.vsub(faces,projected),slope))
    moving=tuple(g.lt(0.,g.abs(channel)) for channel in g.split(slope))
    steps=tuple(g.select(active,distance,3.4028234663852886e38)
                for active,distance in zip(moving,distances))
    step=g.minimum(steps[0],g.minimum(steps[1],steps[2]))
    step=g.select(g.maximum(moving[0],g.maximum(*moving[1:])),step,0.)
    native=g.vadd(projected,g.vscale(slope,step))
    native=g.vop('MINIMUM',g.vop('MAXIMUM',native,(0.,)*3),(1024.,)*3)
    limiting=g.vector(tuple(g.mul(active,g.sub(1.,g.lt(step,distance)))
                            for active,distance in zip(moving,steps)))
    native=g.vselect_components(limiting,faces,native)
    final_legal=_legal(g,native)
    neutral_fraction=g.div(g.mul(t,400-rw),g.sub(400,neutral))
    neutral_cone=g.minimum(1024,g.mul(1024,g.power(neutral_fraction,P)))
    native=g.vselect(final_legal,native,g.vector((neutral_cone,)*3))
    native=g.vselect(legal,direct_native,native)
    positive=g.lt(0,endpoint);white=g.sub(1,g.lt(endpoint,white_point))
    native=g.vselect(white,g.vector((1024.,)*3),native)
    native=g.vscale(native,positive)
    # Report the radius of the returned value, including neutral fallback and
    # endpoint policies, rather than the radius of an abandoned solver trial.
    returned_radius=g.select(legal,chroma,g.select(final_legal,radius,0.))
    returned_radius=g.mul(positive,g.select(white,0.,returned_radius))
    # Keep the tested native value; do not perform another appearance decode.
    parameters=getattr(g,'parameters',None)
    color=(parameters.ap1_to_scene(native) if parameters is not None
           else native if g.prepared.space == 'ACEScg'
           else _linear_map(g,native,g.prepared.from_cones@data.inverse))
    trial_max=g.maximum(g.abs(final_responses[0]),g.maximum(g.abs(final_responses[1]),g.abs(final_responses[2])))
    returned_max=g.select(legal,max_response,g.select(final_legal,trial_max,neutral))
    returned_max=g.mul(positive,g.select(white,rw,returned_max))
    chosen_margin=g.sub(400,returned_max)
    return GuardResult(color,1.,chosen_margin,getattr(state,'saturated',0.),native,returned_radius)
