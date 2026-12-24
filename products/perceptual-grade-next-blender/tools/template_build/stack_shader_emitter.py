"""Emit Stack compute GLSL from the native A02 Grade equations."""

from numbers import Real
from types import SimpleNamespace

from .grade_graph import ParameterBindings, ParameterGraph
from .stack_inverse_shader import INVERSE_SOURCE
from ..kernel.prepare import GAMMA, prepare_linear, viewing


class _Expression:
    __slots__ = ("code", "kind")

    def __init__(self, code, kind="float"):
        self.code = code
        self.kind = kind


def _code(value):
    if isinstance(value, _Expression):
        return value.code
    if isinstance(value, Real):
        return repr(float(value))
    return "vec3(" + ", ".join(_code(item) for item in value) + ")"


class _ComputeParameters:
    """Read the current one-image Grade ABI by Stack row."""

    def __init__(self, graph):
        self.graph = graph

    def scalar(self, slot):
        value = self.graph._emit(
            "vec4", f"texelFetch(grade_parameters, ivec2({slot}, grade_index), 0)",
        )
        return tuple(self.graph._emit("float", f"{value.code}.{channel}")
                     for channel in "xyzw")

    def sample(self, slot):
        values = self.scalar(slot)
        return self.graph.vector(values[:3]), values[3]

    def indexed(self, base, index, *, stride=1):
        return self.sample(f"{base} + {stride} * int({_code(index)})")

    matrix = ParameterBindings.matrix
    output_matrix = ParameterBindings.output_matrix


class _ComputeGraph(ParameterGraph):
    """Use ParameterGraph's A02 math with GLSL expression sockets."""

    def __init__(self):
        self.tree = SimpleNamespace(bl_idname="ShaderNodeTree")
        self.lines = []
        self._expressions = {}
        fl, aw = viewing()
        self.prepared = SimpleNamespace(fl=fl, aw=aw, gamma=GAMMA)
        self.parameters = _ComputeParameters(self)

    def _emit(self, kind, expression):
        key = kind, expression
        if key not in self._expressions:
            result = _Expression(f"v{len(self.lines)}", kind)
            self.lines.append(f"    {kind} {result.code} = {expression};")
            self._expressions[key] = result
        return self._expressions[key]

    def op(self, operation, *values):
        a = tuple(_code(value) for value in values) + ("", "", "")
        expression = {
            "ADD": f"({a[0]} + {a[1]})",
            "SUBTRACT": f"({a[0]} - {a[1]})",
            "MULTIPLY": f"({a[0]} * {a[1]})",
            "MULTIPLY_ADD": f"({a[0]} * {a[1]} + {a[2]})",
            "DIVIDE": f"safe_divide({a[0]}, {a[1]})",
            "ABSOLUTE": f"abs({a[0]})",
            "MAXIMUM": f"max({a[0]}, {a[1]})",
            "MINIMUM": f"min({a[0]}, {a[1]})",
            "SQRT": f"sqrt(max(0.0, {a[0]}))",
            "POWER": f"pow(max(0.0, {a[0]}), {a[1]})",
            "FLOOR": f"floor({a[0]})",
            "FLOORED_MODULO": f"mod({a[0]}, {a[1]})",
            "SINE": f"sin({a[0]})",
            "ARCSINE": f"asin({a[0]})",
            "COSINE": f"cos({a[0]})",
            "SIGN": f"sign({a[0]})",
            "LESS_THAN": f"float({a[0]} < {a[1]})",
            "COMPARE": f"float(abs({a[0]} - {a[1]}) <= {a[2]})",
            "ARCTAN2": f"atan({a[0]}, {a[1]})",
            "EXPONENT": f"exp({a[0]})",
            "LOGARITHM": f"(log({a[0]}) / log({a[1]}))",
        }[operation]
        return self._emit("float", expression)

    def vop(self, operation, *values):
        a = tuple(_code(value) for value in values) + ("", "", "")
        expression = {
            "ADD": f"({a[0]} + {a[1]})",
            "SUBTRACT": f"({a[0]} - {a[1]})",
            "MULTIPLY": f"({a[0]} * {a[1]})",
            "MULTIPLY_ADD": f"({a[0]} * {a[1]} + {a[2]})",
            "DIVIDE": f"safe_divide({a[0]}, {a[1]})",
            "SCALE": f"({a[0]} * {a[1]})",
            "ABSOLUTE": f"abs({a[0]})",
            "MINIMUM": f"min({a[0]}, {a[1]})",
            "MAXIMUM": f"max({a[0]}, {a[1]})",
            "POWER": f"pow(max(vec3(0.0), {a[0]}), {a[1]})",
            "SIGN": f"sign({a[0]})",
        }[operation]
        return self._emit("vec3", expression)

    def select(self, condition, yes, no):
        if isinstance(condition, Real):
            return yes if condition else no
        return self._emit("float", f"({_code(condition)} > 0.0 ? {_code(yes)} : {_code(no)})")

    def vselect(self, condition, yes, no):
        if isinstance(condition, Real):
            return yes if condition else no
        return self._emit("vec3", f"({_code(condition)} > 0.0 ? {_code(yes)} : {_code(no)})")

    def vselect_components(self, condition, yes, no):
        return self._emit("vec3", f"mix({_code(no)}, {_code(yes)}, greaterThan({_code(condition)}, vec3(0.0)))")

    def clamp(self, value, low=0.0, high=1.0):
        return self._emit("float", f"clamp({_code(value)}, {_code(low)}, {_code(high)})")

    def vector(self, values):
        return self._emit("vec3", _code(values))

    def split(self, value):
        code = _code(value)
        return tuple(self._emit("float", f"({code}).{channel}") for channel in "xyz")

    def dot(self, value, row):
        return self._emit("float", f"dot({_code(value)}, {_code(row)})")

    def matrix(self, value, rows):
        return self.vector(tuple(self.dot(value, row) for row in rows))

    def _texture_mix(self, factor, low, high, *, vector=False):
        kind = "vec3" if vector else "float"
        return self._emit(kind, f"mix({_code(low)}, {_code(high)}, {_code(factor)})")


def grade_source():
    """Generate Stack Grade GLSL from the canonical native equations."""
    sections = [_PREAMBLE]

    def emit(signature, graph, result):
        sections.extend((signature + " {", *graph.lines, f"    return {result};", "}"))

    graph = _ComputeGraph()
    encoded = graph.encode_open_cones(_Expression("cones", "vec3"))
    emit("vec3 encode_open_cones(vec3 cones)", graph,
         _code(graph.vector((encoded.J_A, encoded.a, encoded.b))))

    graph = _ComputeGraph()
    rgb = _Expression("rgb", "vec3")
    converted = graph.parameters.matrix(rgb)
    emit("vec3 stack_enter(vec3 rgb)", graph, f"encode_open_cones({_code(converted)})")

    graph = _ComputeGraph()
    linear = prepare_linear(space="ACEScg")
    cones = graph.matrix(_Expression("rgb", "vec3"), linear.to_cones)
    emit("vec3 target_cones(vec3 rgb)", graph, _code(cones))

    stages = ("warp6", "tone", "black", "toning", "saturate", "chroma_shoulder", "expose")

    def emit_stages(inverse):
        for name in stages:
            graph = _ComputeGraph()
            state = graph._state(*graph.split(_Expression("chart", "vec3")))
            result = getattr(graph, name)(state, inverse=inverse)
            prefix = "undo" if inverse else "stage"
            if name == "chroma_shoulder":
                result, valid = result
                if inverse:
                    emit("vec4 undo_shoulder(vec3 chart)", graph,
                         f"vec4({_code(result.J_A)}, {_code(result.a)}, {_code(result.b)}, {_code(valid)})")
                    continue
            emit(f"vec3 {prefix}_{name}(vec3 chart)", graph,
                 _code(graph.vector((result.J_A, result.a, result.b))))

    emit_stages(False)
    for name, cones_only in (("stack_release", False), ("decode_cones", True)):
        graph = _ComputeGraph()
        ja, a, b = graph.split(_Expression("chart", "vec3"))
        decoded = graph.decode_chart(ja, a, b, cones_only=cones_only)
        emit(f"vec3 {name}(vec3 chart)", graph,
             f"{_code(decoded.valid)} > 0.0 ? {_code(decoded.color)} : vec3(uintBitsToFloat(0x7f800000u))")

    sections.append("""vec3 grade_value(vec3 input_value) {
    vec3 chart = stage_warp6(stack_enter(input_value));
    chart = stage_tone(chart);
    chart = stage_black(chart);
    chart = stage_toning(chart);
    chart = stage_saturate(chart);
    chart = stage_chroma_shoulder(chart);
    chart = stage_expose(chart);
    return stack_release(chart);
}""")
    sections.append("#ifdef STACK_INVERSE")
    emit_stages(True)
    sections.extend((INVERSE_SOURCE, "#endif"))
    return "\n".join(sections)


_PREAMBLE = r"""
float safe_divide(float a, float b) { return b == 0.0 ? 0.0 : a / b; }
vec3 safe_divide(vec3 a, vec3 b) {
    return vec3(safe_divide(a.x, b.x), safe_divide(a.y, b.y), safe_divide(a.z, b.z));
}
"""


__all__ = ("grade_source",)
