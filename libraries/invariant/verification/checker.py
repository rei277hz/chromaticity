"""Generate proof obligations from source and a separate requirements file."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from types import ModuleType

import z3

from .diagnostics import checking, location_for, position
from .model import Source, Type, Record, VerificationError
from .symbolic import (Interpreter, Sequence, Label, label_sort, IDENTITY,
                       OPTIONALS, optional_type, is_identity, is_text,
                       boolean, equal)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _assertions(claim):
    # A Python proof with several assertions has one claim name. Preserve
    # the original statement boundaries for evaluation and diagnostics.
    return claim.get("assertions", [claim["assert"]])


def validate_requirements(source, requirements):
    required = {"version", "state", "event", "initializers", "step", "invariants"}
    allowed = required | {"contracts", "properties", "witnesses", "mutations", "description"}
    if not isinstance(requirements, dict) or set(requirements) - allowed or required - set(requirements):
        raise VerificationError("Missing or unknown requirements fields")
    if requirements["version"] != 1 or type(requirements["version"]) is not int:
        raise VerificationError("Unsupported requirements version")
    for key in ("state", "event"):
        if requirements[key] not in source.records:
            raise VerificationError("Unknown " + key + " record")
    if not requirements["initializers"] or not isinstance(requirements["initializers"], list):
        raise VerificationError("At least one initializer is required")
    for name in requirements["initializers"]:
        if name not in source.functions or source.signatures[name][1] != Type("record", (requirements["state"],)):
            raise VerificationError("Initializers must return the state record")
    step = requirements["step"]
    if step not in source.functions:
        raise VerificationError("Unknown transition function")
    parameters, returns = source.signatures[step]
    if list(parameters.values()) != [Type("record", (requirements["state"],)), Type("record", (requirements["event"],))]:
        raise VerificationError("Transition must take exactly (state, event)")
    tuple_transition = (
        returns.kind == "tuple"
        and len(returns.args) == 2
        and returns.args[0] == Type("record", (requirements["state"],))
    )
    record_transition = False
    if returns.kind == "record":
        fields = source.records[returns.args[0]]
        record_transition = (
            set(fields) == {"state", "effects"}
            and fields["state"] == Type("record", (requirements["state"],))
            and fields["effects"].kind == "record"
        )
    if not tuple_transition and not record_transition:
        raise VerificationError("Transition must return state and effects")
    invariants = requirements["invariants"]
    if not isinstance(invariants, dict) or any(not isinstance(k, str) or not k for k in invariants):
        raise VerificationError("Invariants must be a mapping of nonempty names")
    if not invariants and not requirements.get("properties"):
        raise VerificationError("At least one named invariant or property is required")
    for name, expression in invariants.items():
        with checking(requirements, "invariant." + name):
            source.expression(expression)
    contracts = requirements.get("contracts", {})
    if not isinstance(contracts, dict):
        raise VerificationError("Contracts must be a mapping")
    for name, contract in contracts.items():
        if name not in source.functions or not isinstance(contract, dict) or set(contract) - {"requires", "ensures"}:
            raise VerificationError("Invalid function contract: " + name)
        for key in ("requires", "ensures"):
            if not isinstance(contract.get(key, []), list):
                raise VerificationError("Contract clauses must be lists")
            for index, expression in enumerate(contract.get(key, [])):
                kind = "contract" if key == "ensures" else "require"
                with checking(requirements, f"{kind}.{name}.{index}"):
                    source.expression(expression)
    names = set()
    for kind in ("properties", "witnesses"):
        if not isinstance(requirements.get(kind, []), list):
            raise VerificationError(kind + " must be a list")
        for claim in requirements.get(kind, []):
            if not isinstance(claim, dict) or {"name", "assert"} - set(claim) or set(claim) - {"name", "variables", "assume", "lets", "assert", "assertions"}:
                raise VerificationError("Invalid " + kind + " declaration")
            name = claim["name"]
            if not isinstance(name, str) or not name or name in names:
                raise VerificationError("Claim names must be unique and nonempty")
            names.add(name)
            label = ("property." if kind == "properties" else "witness.") + name
            if "assertions" in claim:
                expressions = claim["assertions"]
                if (not isinstance(expressions, list) or len(expressions) < 2
                        or any(not isinstance(text, str) for text in expressions)
                        or " and ".join(f"({text})" for text in expressions) != claim["assert"]):
                    raise VerificationError("Inconsistent assertion list for " + label)
            if not isinstance(claim.get("variables", {}), dict) or not isinstance(claim.get("lets", {}), dict) or not isinstance(claim.get("assume", []), list):
                raise VerificationError("Invalid claim bindings")
            for key, typ in claim.get("variables", {}).items():
                if not key.isidentifier() or key in source.functions or key in source.records:
                    raise VerificationError("Invalid claim variable")
                with checking(requirements, label, "variable." + key):
                    source.annotation(ast.parse(typ, mode="eval").body)
            for key, expression in claim.get("lets", {}).items():
                if not key.isidentifier() or key in claim.get("variables", {}) or key in source.functions or key in source.records:
                    raise VerificationError("Invalid or duplicate let binding")
                with checking(requirements, label, "let." + key):
                    source.expression(expression)
            for index, expression in enumerate(claim.get("assume", [])):
                with checking(requirements, label, f"assume.{index}"):
                    source.expression(expression)
            for index, expression in enumerate(_assertions(claim)):
                with checking(requirements, label, str(index)):
                    source.expression(expression)
    for mutation in requirements.get("mutations", []):
        if not isinstance(mutation, dict) or {"name", "function", "target", "replacement"} - set(mutation) or set(mutation) - {"name", "function", "target", "replacement", "detects"}:
            raise VerificationError("Invalid mutation declaration")
        if (not isinstance(mutation["name"], str) or not mutation["name"]
                or mutation["function"] not in source.functions or mutation["name"] in names):
            raise VerificationError("Unknown mutation function or duplicate name")
        names.add(mutation["name"])
        with checking(requirements, "mutation." + mutation["name"]):
            source.expression(mutation["target"])
            source.expression(mutation["replacement"])
        if not isinstance(mutation.get("detects", []), list) or any(not isinstance(x, str) for x in mutation.get("detects", [])):
            raise VerificationError("Mutation detects must list obligation names")


class Checker:
    def __init__(self, source, requirements, output=None, timeout_ms=5000):
        self.source = source
        self.requirements = requirements
        self.output = Path(output) if output is not None else None
        self.timeout_ms = timeout_ms
        self.obligations = []
        self.names = set()
        self.models = {}
        self.replays = {}
        self.function_inputs = {}
        # Keep elapsed seconds out of the content-addressed proof report.
        self.timings = {}

    def interpreter(self):
        return Interpreter(self.source, self.requirements)

    def prove(self, name, premises, conclusion, *, reasons=None):
        """Check an exact conjunction as independent counterexample queries.

        Distributing conjunctions through implication does not establish or
        assume any intermediate lemma: every component retains its original
        guards and premises. Their counterexamples form the original query's
        disjunction, so one SAT component refutes the entire conclusion.
        """
        def conjuncts(value):
            if z3.is_and(value):
                return [part for child in value.children() for part in conjuncts(child)]
            if z3.is_implies(value):
                return [z3.Implies(value.arg(0), part) for part in conjuncts(value.arg(1))]
            return [value]

        premises, conclusion = boolean(premises), boolean(conclusion)
        if reasons is None:
            clauses = conjuncts(conclusion)
        else:
            clauses, labels = [], []
            for reason, part in zip(reasons, conclusion.children(), strict=True):
                parts = conjuncts(part)
                clauses.extend(parts)
                labels.extend([reason] * len(parts))
        queries = [z3.And(premises, z3.Not(clause)) for clause in clauses or [z3.BoolVal(True)]]
        item = self.solve(name, z3.And(premises, z3.Not(conclusion)), components=queries)
        if reasons is not None and not item["ok"]:
            for component in item["components"]:
                if component["actual"] != "unsat" and labels:
                    component["check"] = labels[component["index"]]
        return item

    def solve(self, name, condition, expected="unsat", category="proof", *, components=None):
        started = perf_counter()
        if name in self.names:
            raise VerificationError("Duplicate obligation name: " + name)
        if components is not None and expected != "unsat":
            raise VerificationError("Only proof conjunctions can be decomposed")
        self.names.add(name)
        queries = [condition] if components is None else components
        answer, counterexample, reasons, outcomes = z3.unsat, None, [], []
        solved = {}
        for index, query in enumerate(queries):
            simplified = z3.simplify(boolean(query))
            identity = simplified.get_id()
            cached = solved.get(identity)
            if cached is None:
                model, reason = None, None
                if z3.is_false(simplified):
                    actual = z3.unsat
                else:
                    solver = z3.Solver()
                    solver.set(timeout=self.timeout_ms)
                    solver.add(simplified)
                    actual = solver.check()
                    if actual == z3.sat:
                        model = solver.model()
                    elif actual == z3.unknown:
                        reason = solver.reason_unknown()
                # Retain the AST itself so Z3 cannot reuse its identity while
                # this obligation is checking another component.
                solved[identity] = (simplified, actual, model, reason)
            else:
                _, actual, model, reason = cached
            component = {"index": index, "actual": str(actual)}
            if actual == z3.sat:
                answer = z3.sat
                if counterexample is None:
                    counterexample = model
            elif actual == z3.unknown:
                if answer != z3.sat:
                    answer = z3.unknown
                reasons.append(reason)
                component["reason"] = reason
            outcomes.append(component)
        item = {"name": name, "expected": expected, "actual": str(answer), "ok": str(answer) == expected, "category": category}
        if components is not None:
            item["components"] = outcomes
        if answer == z3.sat and expected == "unsat":
            self.models[name] = counterexample
            item["counterexample"] = {str(d): str(counterexample[d]) for d in counterexample.decls()}
        if answer == z3.unknown:
            item["reason"] = "; ".join(dict.fromkeys(reasons))
        if not item["ok"]:
            location = location_for(self.requirements, name)
            if location:
                item["location"] = location
        self.timings[name] = perf_counter() - started
        if self.output is not None:
            # The artifact is always the complete original obligation, not a
            # successfully discharged component or an assumed summary.
            artifact = z3.Solver()
            artifact.add(z3.simplify(boolean(condition)))
            filename = f"{len(self.obligations):04d}-" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".smt2"
            directory = self.output / "obligations"
            directory.mkdir(parents=True, exist_ok=True)
            query = ("; " + name + "\n; expected " + expected + "\n" + artifact.to_smt2()).encode()
            (directory / filename).write_bytes(query)
            item["smt2"] = "obligations/" + filename
            item["smt2_sha256"] = sha256(query)
        self.obligations.append(item)
        return item

    def safety(self, name, interpreter, premises):
        return self._safety_checks(name, interpreter.safety, premises)

    def _safety_checks(self, name, safety, premises):
        return self.prove("defined." + name, premises,
                          z3.And(*(condition for _, condition in safety)),
                          reasons=[reason for reason, _ in safety])

    def invariants(self, interpreter, state, guard=True):
        return {name: self._expression(interpreter, expression, {"state": state}, guard,
                                       "invariant." + name)
                for name, expression in self.requirements["invariants"].items()}

    def _expression(self, interpreter, expression, env, guard, label, *, binding=False):
        with checking(self.requirements, label):
            origin = position(location_for(self.requirements, label))
            value = interpreter.expression(expression, env, guard, origin=origin)
            return value if binding else boolean(value)

    def run(self, focus=None):
        """A focused check is diagnostic only. Only the full run can certify."""
        if focus is not None:
            focus = {focus} if isinstance(focus, str) else set(focus)
            known = {
                prefix + claim["name"]
                for kind, prefix in (("properties", "property."), ("witnesses", "witness."))
                for claim in self.requirements.get(kind, [])
            }
            known.update(f"contract.{name}.{index}"
                         for name, contract in self.requirements.get("contracts", {}).items()
                         for index, _ in enumerate(contract.get("ensures", [])))
            if not focus or focus - known:
                raise VerificationError("Unknown or empty proof focus: " + ", ".join(sorted(focus - known)))
        if focus is None or any(name.startswith("contract.") for name in focus):
            self._functions(focus)
        if focus is None:
            self._transitions()
        for kind, prefix in (("properties", "property."), ("witnesses", "witness.")):
            for claim in self.requirements.get(kind, []):
                name = prefix + claim["name"]
                if focus is None or name in focus:
                    self._claim(name, claim, kind == "witnesses")
        return self.obligations

    def _functions(self, focus):
        # Every function is checked, including helpers not reached by any property.
        order = []
        def visit(name):
            if name in order:
                return
            for node in ast.walk(self.source.functions[name]):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.source.functions:
                    visit(node.func.id)
            order.append(name)
        for name in self.source.functions:
            visit(name)
        for name in order:
            if focus is not None and not any(key.startswith(f"contract.{name}.") for key in focus):
                continue
            parameters, _ = self.source.signatures[name]
            i = self.interpreter()
            env = {key: i.symbol(name + "." + key, typ) for key, typ in parameters.items()}
            self.function_inputs[name] = dict(env)
            premises = []
            if name == self.requirements["step"]:
                premises.extend(self.invariants(i, next(iter(env.values()))).values())
            contract = self.requirements.get("contracts", {}).get(name, {})
            for index, expression in enumerate(contract.get("requires", [])):
                premises.append(self._expression(i, expression, env, z3.And(*premises),
                                                 f"require.{name}.{index}"))
            assumptions_safety = list(i.safety)
            i.safety.clear()
            input_domain = z3.And(*i.domains)
            input_assumptions = z3.And(input_domain, *premises)
            self.solve("premise." + name, input_assumptions, "sat", "nonvacuity")
            if assumptions_safety:
                self._safety_checks("premise." + name, assumptions_safety, input_domain)
            result = i.call(name, [], env, input_assumptions, check_preconditions=False)
            assumptions = z3.And(z3.And(*i.domains), *premises)
            env["result"] = result
            conclusions = {}
            for index, expression in enumerate(contract.get("ensures", [])):
                label = f"contract.{name}.{index}"
                if focus is None or label in focus:
                    conclusions[label] = self._expression(i, expression, env, input_assumptions, label)
            self.safety(name, i, assumptions)
            for label, conclusion in conclusions.items():
                self.prove(label, z3.And(assumptions, *i.assumptions), conclusion)

    def _transitions(self):
        for name in self.requirements["initializers"]:
            i = self.interpreter()
            env = {key: i.symbol("init." + key, typ) for key, typ in self.source.signatures[name][0].items()}
            premises = []
            for expression in self.requirements.get("contracts", {}).get(name, {}).get("requires", []):
                premises.append(boolean(i.expression(expression, env, z3.And(*premises))))
            input_assumptions = z3.And(*i.domains, *premises)
            result = i.call(name, [], env, input_assumptions)
            invariants = self.invariants(i, result, input_assumptions)
            assumptions = z3.And(*i.domains, *premises)
            self.safety("init." + name, i, assumptions)
            for invariant, conclusion in invariants.items():
                self.solve("init." + name + "." + invariant, z3.And(assumptions, *i.assumptions, z3.Not(conclusion)))

        event_type = self.source.records[self.requirements["event"]]
        tag = event_type.get("kind")
        variants = tag.args if tag and tag.kind == "literal" else (None,)
        for variant in variants:
            i = self.interpreter()
            state = i.symbol("state", Type("record", (self.requirements["state"],)))
            event = i.symbol("event", Type("record", (self.requirements["event"],)))
            if variant is not None:
                event = Record(event.name, event.fields | {'kind': variant})
            premises = list(self.invariants(i, state).values())
            if variant is not None:
                premises.append(equal(event.fields["kind"], variant))
            step_name = self.requirements['step']
            arguments = dict(zip(self.source.signatures[step_name][0], (state, event)))
            for expression in self.requirements.get('contracts', {}).get(step_name, {}).get('requires', []):
                premises.append(boolean(i.expression(expression, arguments, z3.And(*premises))))
            input_assumptions = z3.And(*i.domains, *premises)
            result = i.call(self.requirements["step"], [state, event], {}, input_assumptions)
            result_state = result[0] if isinstance(result, tuple) else result.fields["state"]
            conclusions = self.invariants(i, result_state, input_assumptions)
            assumptions = z3.And(*i.domains, *premises)
            label = "all" if variant is None else str(variant)
            self.solve("premise.event." + label, assumptions, "sat", "nonvacuity")
            self.safety("event." + label, i, assumptions)
            for invariant, conclusion in conclusions.items():
                self.solve("preserve." + label + "." + invariant, z3.And(assumptions, *i.assumptions, z3.Not(conclusion)))

    def _claim(self, name, claim, witness):
        i = self.interpreter()
        env = {key: i.symbol(key, self.source.annotation(ast.parse(typ, mode="eval").body))
               for key, typ in claim.get("variables", {}).items()}
        inputs = dict(env)
        # Only earlier premises may guard later premises. Assertions neither
        # establish facts for sibling assertions nor suppress their safety.
        premises = []
        for index, expression in enumerate(claim.get("assume", [])):
            premises.append(self._expression(i, expression, env, z3.And(*premises),
                                             f"{name}.assume.{index}"))
        assumption_safety = list(i.safety)
        i.safety.clear()
        input_domain = z3.And(*i.domains)
        input_assumptions = z3.And(input_domain, *premises)
        for key, expression in claim.get("lets", {}).items():
            env[key] = self._expression(i, expression, env, input_assumptions,
                                        f"{name}.let.{key}", binding=True)
        assertions = _assertions(claim)
        conclusions = []
        for index, expression in enumerate(assertions):
            conclusions.append(self._expression(i, expression, env, input_assumptions,
                                                f"{name}.{index}"))
        assumptions = z3.And(*i.domains, *premises)
        if assumption_safety:
            self._safety_checks("premise." + name, assumption_safety, input_domain)
        self.solve("premise." + name, assumptions, "sat", "nonvacuity")
        self.safety(name, i, assumptions)
        conclusion = conclusions[0] if len(conclusions) == 1 else z3.And(*conclusions)
        if witness:
            # All assertions must hold for one and the same model.
            item = self.solve(name, z3.And(assumptions, *i.assumptions, conclusion), "sat", "witness")
        else:
            components = None
            if len(conclusions) > 1:
                components = [z3.And(assumptions, *i.assumptions, z3.Not(part)) for part in conclusions]
            item = self.solve(name, z3.And(assumptions, *i.assumptions, z3.Not(conclusion)),
                              components=components)
            self.replays[name] = (claim, inputs)
        if not item["ok"]:
            item["expression"] = claim["assert"]
            for check in item.get("components", []):
                if check["actual"] != "unsat":
                    index = check["index"]
                    check["expression"] = assertions[index]
                    origin = location_for(self.requirements, f"{name}.{index}")
                    if origin:
                        check["location"] = origin

    def describe_failures(self):
        """Replay failed assertions for explanation only, never to authorize success."""
        for item in self.obligations:
            name = item["name"]
            if name in self.models and (name in self.replays or name.startswith("contract.")):
                item["replay"] = replay(self, [name])


def _mutate(source, mutation, requirements=None):
    tree = copy.deepcopy(source.tree)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == mutation["function"])
    target = ast.dump(source.expression(mutation["target"]), include_attributes=False)
    matches = [node for node in ast.walk(function) if isinstance(node, ast.expr) and ast.dump(node, include_attributes=False) == target]
    if len(matches) != 1:
        positions = ", ".join(source.position(node) for node in matches[:5])
        where = "matches at " + positions if matches else "function at " + source.position(function)
        with checking(requirements, "mutation." + mutation["name"]):
            raise VerificationError(
                f"Mutation selector must match exactly once: {mutation['function']} "
                f"target {mutation['target']!r} ({len(matches)} matches, {where})")
    class Replace(ast.NodeTransformer):
        def visit(self, node):
            if node is matches[0]:
                return ast.copy_location(source.expression(mutation["replacement"]), node)
            return super().visit(node)
    return Source(ast.unparse(ast.fix_missing_locations(Replace().visit(tree))),
                  filename=f"<mutation {mutation['name']}>")


def verifier_identity():
    directory = Path(__file__).parent
    return {p.name: sha256(p.read_bytes()) for p in sorted(directory.glob("*.py"))
            if p.name != "__init__.py"}


def solver_identity():
    directory = Path(z3.__file__).parent
    binaries = sorted([*(directory / "lib").glob("libz3.so*"), *(directory / "lib").glob("libz3*.dylib")])
    if not binaries:
        raise VerificationError("Cannot identify the packaged Z3 shared library")
    return {name: sha256((directory / name).read_bytes()) for name in ("z3.py", "z3core.py")} | {"libz3": sha256(binaries[0].read_bytes())}


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise VerificationError("Duplicate requirements key: " + key)
        value[key] = item
    return value


def _decode_model_value(model, value, module):
    from .model import Record
    if value is None:
        return None
    if isinstance(value, Record):
        return getattr(module, value.name)(**{key: _decode_model_value(model, item, module) for key, item in value.fields.items()})
    if isinstance(value, tuple):
        return tuple(_decode_model_value(model, item, module) for item in value)
    if isinstance(value, Label):
        constructors = label_sort(value.alternatives)[1]
        actual = model.eval(value.value, model_completion=True)
        return value.alternatives[next(index for index, constructor in enumerate(constructors) if actual.eq(constructor))]
    if isinstance(value, Sequence):
        length = model.eval(value.length, model_completion=True).as_long()
        # This is a diagnostic resource bound, never a proof-domain restriction.
        if not 0 <= length <= 1000000:
            raise VerificationError('Counterexample is too large to replay')
        return tuple(_decode_model_value(model, value.at(index), module) for index in range(length))
    if type(value) in (bool, int, str):
        return value
    if is_identity(value):
        if z3.is_true(model.eval(IDENTITY.is_integer_identity(value), model_completion=True)):
            return _decode_model_value(model, IDENTITY.integer_value(value), module)
        return _decode_model_value(model, IDENTITY.text_value(value), module)
    if optional_type(value) is not None:
        sort = OPTIONALS[optional_type(value).kind]
        concrete = model.eval(value, model_completion=True)
        if z3.is_true(model.eval(sort.is_optional_none(concrete), model_completion=True)):
            return None
        if z3.is_true(model.eval(sort.is_optional_some(concrete), model_completion=True)):
            return _decode_model_value(model, sort.optional_value(concrete), module)
    if is_text(value):
        length = model.eval(z3.Length(value), model_completion=True).as_long()
        if not 0 <= length <= 1000000:
            raise VerificationError('Counterexample text is too large to replay')
        return ''.join(chr(model.eval(value[index], model_completion=True).as_long()) for index in range(length))
    concrete = model.eval(value, model_completion=True)
    if z3.is_int_value(concrete):
        return concrete.as_long()
    if z3.is_true(concrete) or z3.is_false(concrete):
        return z3.is_true(concrete)
    raise VerificationError('Counterexample did not decode concretely')


def replay(checker, names):
    from .evaluator import Evaluator
    module = ModuleType('_invariant_mutation_' + str(id(checker)))
    sys.modules[module.__name__] = module
    try:
        exec(compile(checker.source.tree, '<checked mutation>', 'exec'), module.__dict__)
        evaluator = Evaluator(module, checker.requirements, checker.source.schema())
        cases = []
        for name in names:
            model = checker.models.get(name)
            if model is None:
                return {'ok': False, 'reason': 'Concrete replay requires a SAT obligation', 'cases': cases}
            if name in checker.replays:
                claim, symbolic = checker.replays[name]
                env = {key: _decode_model_value(model, value, module) for key, value in symbolic.items()}
                original = dict(env)
                if any(evaluator.expression(expression, env) is not True for expression in claim.get('assume', [])):
                    return {'ok': False, 'reason': 'Counterexample premises did not replay', 'cases': cases}
                for key, expression in claim.get('lets', {}).items():
                    env[key] = evaluator.expression(expression, env)
                # Do not short-circuit later assertions. An exception or an
                # invalid result in any statement prevents concrete replay.
                outcomes = [evaluator.expression(expr, env) for expr in _assertions(claim)]
                if any(type(result) is not bool for result in outcomes) or all(outcomes):
                    return {'ok': False, 'reason': 'Counterexample conclusion did not replay', 'cases': cases}
                cases.append({
                    'obligation': name,
                    'inputs': {key: repr(value) for key, value in original.items()},
                    'values': {key: repr(env[key]) for key in claim.get("lets", {})
                               if not key.startswith("__proof_")},
                    'failed_assertions': [index for index, result in enumerate(outcomes) if not result],
                    'counterexample': True,
                })
                continue
            if name.startswith('contract.'):
                parts = name.split('.')
                function, clause = parts[1], int(parts[2])
                if function not in checker.function_inputs:
                    return {'ok': False, 'reason': 'Contract replay inputs are unavailable', 'cases': cases}
                symbolic = checker.function_inputs[function]
                inputs = {key: _decode_model_value(model, value, module) for key, value in symbolic.items()}
                arguments = [inputs[key] for key in checker.source.signatures[function][0]]
                result = getattr(module, function)(*arguments)
                postcondition = checker.requirements['contracts'][function]['ensures'][clause]
                if evaluator.expression(postcondition, inputs | {'result': result}) is not False:
                    return {'ok': False, 'reason': 'Contract counterexample did not replay', 'cases': cases}
                cases.append({'obligation': name, 'function': function,
                              'inputs': {key: repr(value) for key, value in inputs.items()},
                              'values': {'result': repr(result)}, 'counterexample': True})
                continue
            return {'ok': False, 'reason': 'Concrete replay has no independent assertion for ' + name, 'cases': cases}
        return {'ok': bool(cases), 'cases': cases}
    except (ValueError, TypeError, ArithmeticError, IndexError, AttributeError,
            KeyError, NameError, StopIteration, z3.Z3Exception) as error:
        return {'ok': False, 'reason': f'{type(error).__name__}: {error}', 'cases': []}
    finally:
        sys.modules.pop(module.__name__, None)


def verify(source_path, requirements_path, output_path=None, timeout_ms=5000,
           required_properties=(), required_witnesses=(), required_mutations=()):
    """Run the complete proof in one process for framework clients."""
    from .pipeline import Proof, prepare_output

    output = prepare_output(output_path)
    proof = Proof(source_path, requirements_path, timeout_ms, {
        "properties": required_properties, "witnesses": required_witnesses,
        "mutations": required_mutations,
    })
    return proof.verify(output)


def verify_receipt(source_path, requirements_path, receipt_path):
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text(), object_pairs_hook=_unique_object)
    return (receipt.get("version") == 3
            and receipt.get("source_sha256") == sha256(Path(source_path).read_bytes())
            and receipt.get("specification_sha256") == sha256(Path(requirements_path).read_bytes())
            and receipt.get("normalized_sha256") == sha256((receipt_path.parent / "requirements.json").read_bytes())
            and receipt.get("report_sha256") == sha256((receipt_path.parent / "report.json").read_bytes())
            and receipt.get("verifier_sha256") == verifier_identity()
            and receipt.get("solver") == z3.get_version_string()
            and receipt.get("solver_sha256") == solver_identity())
