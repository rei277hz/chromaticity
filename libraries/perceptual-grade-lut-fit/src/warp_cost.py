"""Scalar work in a Grade trace, split into per-pixel work and uniform setup.

Trace the model before backend-specific fusion or constant folding. A count
describes the JAX program and the two weighted sums are relative estimates.
They do not predict execution times or the instruction mix of a particular GPU.
"""
from collections import Counter, defaultdict
from math import prod
import re

import jax
from jax.extend import core


WEIGHTS = {
    "cpu": dict(arithmetic=1, lookup=2, division=6, sqrt=4, exp_log=12, pow=24, trig=16, inverse_trig=24),
    "gpu": dict(arithmetic=1, lookup=4, division=4, sqrt=4, exp_log=4, pow=10, trig=8, inverse_trig=16),
}
_CATEGORIES = {
    "arithmetic": "abs add add_any sub mul neg sign max min floor ceil round eq ne lt le gt ge and or xor not "
                  "shift_left shift_right_logical shift_right_arithmetic is_finite nextafter square",
    "lookup": "dynamic_slice gather",
    "division": "div rem reciprocal",
    "sqrt": "sqrt rsqrt",
    "exp_log": "exp exp2 expm1 log log1p log2",
    "pow": "pow",
    "trig": "cos sin tan",
    "inverse_trig": "acos asin atan atan2",
}
_ELEMENTWISE = {name: group for group, names in _CATEGORIES.items() for name in names.split()}
_VIEWS = set(("bitcast_convert_type broadcast_in_dim concatenate convert_element_type copy device_put "
              "iota optimization_barrier pad reshape rev slice split squeeze stack stop_gradient transpose unstack").split())
_REDUCTIONS = {"reduce_sum", "reduce_prod", "reduce_max", "reduce_min", "reduce_or", "reduce_and"}
_SCOPE = re.compile(r"(?:^|[/()])pg_([^/()]+)")


def _size(value):
    return prod(int(n) for n in value.aval.shape)


def _count(eqn):
    """Scalarize each live primitive. Include both inputs to a vector select."""
    name = eqn.primitive.name
    if name in _VIEWS:
        return {}
    out = sum(map(_size, eqn.outvars))
    if name in _ELEMENTWISE:
        return {_ELEMENTWISE[name]: out}
    if name == "select_n":
        return {"arithmetic": out * (len(eqn.invars) - 2)}
    if name == "clamp":
        return {"arithmetic": 2 * out}
    if name == "integer_pow":
        # Binary exponentiation and one reciprocal for negative powers.
        n = int(eqn.params["y"])
        return {"arithmetic": max(0, n.bit_length() + n.bit_count() - 2) * out,
                "division": out if n < 0 else 0}
    if name == "dot_general":
        axes = eqn.params["dimension_numbers"][0][0]
        extent = prod(int(eqn.invars[0].aval.shape[i]) for i in axes)
        return {"arithmetic": out * max(0, 2 * extent - 1)}
    if name in _REDUCTIONS or name in ("argmin", "argmax", "cumsum", "cumprod"):
        size = _size(eqn.invars[0])
        if name in ("cumsum", "cumprod"):
            out = size // max(1, eqn.invars[0].aval.shape[eqn.params["axis"]])
        # Arg reductions must also choose the index of the winner.
        return {"arithmetic": max(0, size - out) * (2 if name in ("argmin", "argmax") else 1)}
    if name in ("scatter", "scatter-add", "scatter-mul", "dynamic_update_slice"):
        writes = _size(eqn.invars[1 if name == "dynamic_update_slice" else 2])
        return {"lookup": writes, "arithmetic": writes if name in ("scatter-add", "scatter-mul") else 0}
    if name == "logistic":
        return {"arithmetic": 2 * out, "exp_log": out, "division": out}
    if name == "logaddexp":
        # max(x,y) + log1p(exp(-abs(x-y)))
        return {"arithmetic": 5 * out, "exp_log": 2 * out}
    if name == "call_hi_primitive":
        primitive = eqn.params["_prim"]
        if type(primitive).__name__ == "SearchSorted" and primitive.method == "compare_all":
            # One comparison per knot, then sum the booleans.
            size = eqn.invars[0].aval.shape[primitive.dimension]
            return {"arithmetic": out * max(0, 2 * size - 1)}
    raise ValueError(f"Unclassified live Grade primitive {name} {eqn.params}")


def _trace(jaxpr):
    """Inline JIT and custom derivatives, then retain only ancestors of the requested RGB.

    Different outputs of a call may depend on different inputs. Track each
    result individually so e.g. constructing a lookup table remains setup,
    while reading it at the current pixel hue contributes to the pixel cost.
    """
    uniform, pixel = 0, 1
    nodes = [((), False, None, None), ((), True, None, None)]

    def add(inputs, stage=None, equation=None):
        nodes.append((inputs, any(nodes[i][1] for i in inputs), stage, equation))
        return len(nodes) - 1

    def visit(graph, args, stage):
        if isinstance(graph, core.ClosedJaxpr):
            graph = graph.jaxpr
        env = dict(zip(graph.invars, args, strict=True))
        env.update(dict.fromkeys(graph.constvars, uniform))

        def get(var):
            return uniform if isinstance(var, core.Literal) else env[var]

        for eq in graph.eqns:
            inputs = list(map(get, eq.invars))
            scopes = _SCOPE.findall(str(eq.source_info.name_stack))
            current = scopes[-1] if scopes else stage
            name = eq.primitive.name
            if name == "scan":
                # A static fori_loop is also represented as a scan. Reuse
                # actual dependencies of each carried value on the next pass.
                # The pinned JAX version encodes (constants, carry, slices)
                # as the input tree of the primitive.
                constants, carried, _ = eq.params["ft_in"].unpack()
                nc, end = len(constants), len(constants) + len(carried)
                carry = inputs[nc:end]
                stacked = [[] for _ in eq.outvars[len(carry):]]
                for _ in range(eq.params["length"]):
                    values = visit(eq.params["jaxpr"], inputs[:nc] + carry + inputs[end:], current)
                    for series, v in zip(stacked, values[len(carry):], strict=True):
                        series.append(v)
                    carry = values[:len(carry)]
                outputs = carry + [add(series) for series in stacked]
            elif name == "cond":
                # Count both branches conservatively, as for a vector select.
                branches = [visit(b, inputs[1:], current) for b in eq.params["branches"]]
                outputs = [add([inputs[0], *values]) for values in zip(*branches, strict=True)]
            elif name in ("jit", "pjit", "closed_call", "call", "custom_jvp_call", "custom_vjp_call",
                          "custom_vjp_call_jaxpr", "remat2"):
                nested = next(eq.params[k] for k in ("jaxpr", "call_jaxpr", "fun_jaxpr") if k in eq.params)
                outputs = visit(nested, inputs, current)
            else:
                outputs = [add(inputs, current, eq)] * len(eq.outvars)
            env.update(zip(eq.outvars, outputs, strict=True))
        return list(map(get, graph.outvars))

    live = set(visit(jaxpr, [uniform, pixel], "Other"))
    stages = defaultdict(lambda: (Counter(), Counter()))
    for i in range(len(nodes) - 1, -1, -1):
        if i not in live:
            continue
        parents, varying, stage, eq = nodes[i]
        live.update(parents)
        if eq is not None:
            counts = _count(eq)
            if counts:
                stages[stage][varying].update(counts)
    return stages


def _profile(counts):
    values = {k: int(counts[k]) for k in WEIGHTS["cpu"]}
    result = {"counts": values, "operations": sum(values.values()), "sensitivity": {}}
    for name, weights in WEIGHTS.items():
        base = sum(values[k] for k, weight in weights.items() if weight == 1)
        special = sum(values[k] * weight for k, weight in weights.items() if weight > 1)
        result[name] = base + special
        result["sensitivity"][name] = {"half": base + special / 2., "double": base + 2 * special}
    return result


def combine(stages):
    """Sum stage profiles, keeping uniform and pixel work separate."""
    total, setup = Counter(), Counter()
    for stage in stages.values():
        total.update(stage["counts"])
        setup.update(stage["setup"]["counts"])
    return {**_profile(total), "setup": _profile(setup), "stages": stages}


def measure(function, theta, scene):
    """Trace a pure (settings, one AP1 pixel) → one AP1 pixel function.

    `jax.named_scope("pg_T")` assigns a stage key of `T`. The top level and
    each stage report pixel-dependent operator counts, CPU and GPU scores
    and scores with every non-unit weight halved or doubled. The nested
    `setup` record describes all work that could be shared between pixels.
    """
    if theta.ndim != 1 or scene.shape != (1, 3):
        raise ValueError("Expected a settings vector and one (1,3) AP1 pixel")
    graph = jax.make_jaxpr(function)(theta, scene)
    if len(graph.out_avals) != 1 or graph.out_avals[0].shape != (1, 3):
        raise ValueError("Trace only the single AP1 RGB result of Grade")
    return combine({stage: {**_profile(pixel), "setup": _profile(fixed)}
                    for stage, (fixed, pixel) in sorted(_trace(graph).items())})
