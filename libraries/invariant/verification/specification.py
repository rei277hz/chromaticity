"""Read typed proof declarations as data. No proof module is imported or run."""

import ast

from .model import INTRINSICS, Type, VerificationError, docstring


_IMPORTS = {
    "__future__": {"annotations"},
    "typing": {"Literal", "Optional"},
    "dataclasses": {"replace"},
    "invariant_spec": {
        "machine", "claim", "witness", "invariant", "contract",
        "assume", "requires", "ensures", "mutation", "change",
    },
}


class Specification(dict):
    """The checker's requirements plus diagnostics kept out of the obligations."""

    def __init__(self):
        super().__init__(version=1, invariants={}, contracts={}, properties=[],
                         witnesses=[], mutations=[])
        self.locations = {}
        self.detectors = {}
        self.policy_module = None


def parse_spec(text, source, filename="proof.py", *, policy_module=None):
    """Lower a proof file against the declarations in an already checked Source."""
    try:
        module = ast.parse(text, filename=str(filename), type_comments=True)
    except SyntaxError as error:
        raise VerificationError(
            f"{filename}:{error.lineno or 1}:{error.offset or 1}: {error.msg}") from error
    return _Parser(source, str(filename), policy_module).parse(module)


class _Parser:
    def __init__(self, source, filename, policy_module):
        self.source = source
        self.filename = filename
        self.expected_module = policy_module
        self.spec = Specification()
        self.imports = {}
        self.names = {"int", "str", "bool", "tuple", *INTRINSICS}

    def error(self, node, message):
        line = getattr(node, "lineno", 1)
        column = getattr(node, "col_offset", 0) + 1
        raise VerificationError(f"{self.filename}:{line}:{column}: {message}")

    def locate(self, node, *keys):
        for key in keys:
            self.spec.locations[key] = dict(file=self.filename, line=node.lineno,
                                            column=node.col_offset + 1)

    def parse(self, module):
        for node in ast.walk(module):
            if getattr(node, "type_comment", None) or isinstance(node, ast.TypeIgnore):
                self.error(node, "Use explicit proof annotations instead of type comments")
        for index, node in enumerate(module.body):
            if index == 0 and docstring(node):
                self.spec["description"] = node.value.value
            elif "step" not in self.spec and isinstance(node, ast.ImportFrom):
                self.read_import(node)
            elif "step" not in self.spec and isinstance(node, ast.Expr):
                self.machine(node.value)
            elif "step" in self.spec and isinstance(node, ast.FunctionDef):
                self.declaration(node)
            else:
                self.error(node, "Expected explicit imports, one machine declaration, then decorated proofs")
        if "step" not in self.spec:
            self.error(module, "Missing machine declaration")
        if not self.spec["properties"] and not self.spec["invariants"]:
            self.error(module, "Provide at least one named invariant or property (@claim)")
        return self.spec

    def read_import(self, node):
        if node.level or not node.module:
            self.error(node, "Relative imports are unsupported")
        if node.module == "__future__" and self.imports:
            self.error(node, "Future annotations must precede other imports")
        allowed = _IMPORTS.get(node.module)
        if allowed is None:
            expected = self.spec.policy_module or self.expected_module
            if ((expected and node.module != expected)
                    or (not expected and not node.module.startswith("src."))):
                self.error(node, "Expected the policy module " + (expected or "under src"))
            self.spec.policy_module = node.module
            allowed = self.source.records.keys() | self.source.functions.keys() | self.source.constants.keys()
        for item in node.names:
            if item.asname or item.name not in allowed or item.name in self.names:
                self.error(item, f"Unknown, aliased or duplicate import {item.name} from {node.module}")
            self.names.add(item.name)
            self.imports[item.name] = node.module

    def reference(self, node, choices, description, *, marker=False):
        origin = "invariant_spec" if marker else self.spec.policy_module
        if (not isinstance(node, ast.Name) or node.id not in choices
                or not origin or self.imports.get(node.id) != origin):
            self.error(node, f"Expected an explicitly imported {description}")
        return node.id

    def call(self, node, names, count=1, keyword=None):
        if not isinstance(node, ast.Call):
            self.error(node, "Expected a proof declaration call")
        name = self.reference(node.func, names, " or ".join(sorted(names)), marker=True)
        keys = [] if keyword is None else [keyword]
        if len(node.args) != count or [k.arg for k in node.keywords] != keys:
            self.error(node, f"Invalid {name} arguments")
        return name

    def machine(self, node):
        self.call(node, {"machine"}, 3, "initializers")
        state, event = [self.reference(arg, self.source.records, "record") for arg in node.args[:2]]
        step = self.reference(node.args[2], self.source.functions, "transition function")
        initializers = node.keywords[0].value
        if not isinstance(initializers, ast.Tuple) or not initializers.elts:
            self.error(initializers, "initializers must be a nonempty tuple of functions")
        names = [self.reference(arg, self.source.functions, "initializer") for arg in initializers.elts]
        if len(names) != len(set(names)):
            self.error(initializers, "Duplicate initializer")
        self.spec.update(state=state, event=event, step=step, initializers=names)
        self.locate(node, "machine")

    def annotation(self, node):
        def check_names(part):
            if (isinstance(part, ast.Name) and part.id not in {"int", "bool", "str", "tuple"}
                    and self.imports.get(part.id) not in (self.spec.policy_module, "typing")):
                self.error(part, f"Unknown or unimported type {part.id}")
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                self.error(part, "Use a direct type annotation")
            if (isinstance(part, ast.Subscript) and isinstance(part.value, ast.Name)
                    and part.value.id == "Literal"):
                # Its arguments are values, including string labels, not forward references.
                check_names(part.value)
                return
            for child in ast.iter_child_nodes(part):
                check_names(child)

        check_names(node)
        try:
            return self.source.annotation(node)
        except (TypeError, VerificationError) as error:
            self.error(node, str(error))

    def binding(self, node, name, env):
        if (name in self.names or name in env or name in self.source.records
                or name in self.source.functions or name.startswith("__proof_")):
            self.error(node, f"Duplicate or reserved binding {name}")

    def declaration(self, fn):
        args = fn.args
        if (len(fn.decorator_list) != 1 or getattr(fn, "type_params", ())
                or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults):
            self.error(fn, "Expected one proof decorator and plain typed parameters without defaults")
        decorator = fn.decorator_list[0]
        if isinstance(decorator, ast.Call):
            kind = self.reference(decorator.func, {"contract", "mutation"}, "contract or mutation", marker=True)
        else:
            kind = self.reference(decorator, {"claim", "witness", "invariant"}, "claim, witness or invariant", marker=True)
        self.binding(fn, fn.name, {})
        self.names.add(fn.name)
        env = {}
        for arg in args.args:
            self.binding(arg, arg.arg, env)
            if arg.annotation is None:
                self.error(arg, f"Missing annotation for {arg.arg}")
            env[arg.arg] = self.annotation(arg.annotation)
        body = fn.body[1:] if docstring(fn.body[0]) else fn.body
        if kind == "invariant":
            self.invariant(fn, env, body)
            return
        if not isinstance(fn.returns, ast.Constant) or fn.returns.value is not None:
            self.error(fn, f"@{kind} must return None")
        if kind in {"claim", "witness"}:
            self.claim(fn, env, body, kind)
        elif kind == "contract":
            self.contract(fn, env, body, decorator)
        else:
            self.mutation(fn, env, body, decorator)

    def expression(self, node, env, *, allow_invariant=False):
        if (allow_invariant and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in self.spec["invariants"]):
            if (len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Name)
                    or env.get(node.args[0].id) != Type("record", (self.spec["state"],))):
                self.error(node, "An invariant takes a single state parameter")
            # Only names are substituted. An arbitrary argument could be evaluated
            # zero or multiple times, changing the definedness obligations.
            expression = ast.parse(self.spec["invariants"][node.func.id], mode="eval").body
            for name in ast.walk(expression):
                if isinstance(name, ast.Name) and name.id == "state":
                    name.id = node.args[0].id
            return ast.unparse(expression)
        for part in ast.walk(node):
            if isinstance(part, ast.Name) and part.id not in env and part.id not in INTRINSICS:
                if self.imports.get(part.id) not in (self.spec.policy_module, "dataclasses"):
                    self.error(part, f"Unknown or unimported name {part.id}")
        try:
            self.source.validate_expression(node)
        except VerificationError as error:
            self.error(node, str(error))
        return ast.unparse(node)

    def invariant(self, fn, env, body):
        if (env != {"state": Type("record", (self.spec["state"],))}
                or not isinstance(fn.returns, ast.Name) or fn.returns.id != "bool"
                or len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None):
            self.error(fn, "An invariant must take state, return bool and contain one return expression")
        self.spec["invariants"][fn.name] = self.expression(body[0].value, env)
        tag = self.source.records[self.spec["event"]].get("kind")
        variants = tag.args if tag and tag.kind == "literal" else ("all",)
        self.locate(body[0], f"invariant.{fn.name}",
                    *(f"init.{name}.{fn.name}" for name in self.spec["initializers"]),
                    *(f"preserve.{kind}.{fn.name}" for kind in variants))

    def contract(self, fn, env, body, decorator):
        self.call(decorator, {"contract"})
        target = self.reference(decorator.args[0], self.source.functions, "contract target")
        parameters, result = self.source.signatures[target]
        if list(env.items()) != [*parameters.items(), ("result", result)]:
            self.error(fn, f"Contract parameters must match {target} followed by its typed result")
        if target in self.spec["contracts"] or not body:
            self.error(fn, f"Duplicate or empty contract for {target}")
        contract = {}
        for stmt in body:
            if not isinstance(stmt, ast.Expr):
                self.error(stmt, "Contracts only contain requires and ensures")
            kind = self.call(stmt.value, {"requires", "ensures"})
            if kind == "requires" and "ensures" in contract:
                self.error(stmt, "requires must precede ensures")
            scope = parameters if kind == "requires" else env
            clause = self.expression(stmt.value.args[0], scope, allow_invariant=True)
            clauses = contract.setdefault(kind, [])
            if kind == "ensures":
                self.locate(stmt, f"contract.{target}.{len(clauses)}")
            else:
                self.locate(stmt, f"require.{target}.{len(clauses)}")
                if not clauses:
                    self.locate(stmt, f"premise.{target}", f"defined.premise.{target}")
            clauses.append(clause)
        self.spec["contracts"][target] = contract
        if "ensures" in contract:
            self.spec.detectors[fn.name] = [f"contract.{target}.{i}" for i in range(len(contract["ensures"]))]

    def claim(self, fn, env, body, kind):
        prefix = ("property." if kind == "claim" else "witness.") + fn.name
        variables = {arg.arg: ast.unparse(arg.annotation) for arg in fn.args.args}
        for arg in fn.args.args:
            self.locate(arg, f"{prefix}.variable.{arg.arg}")
        assumptions, bindings, assertions = [], {}, []
        for stmt in body:
            if isinstance(stmt, ast.Assert):
                if stmt.msg is not None:
                    self.error(stmt, "Proof assertions cannot have messages")
                if not assertions:
                    self.locate(stmt, prefix, "defined." + prefix)
                self.locate(stmt, f"{prefix}.{len(assertions)}")
                assertions.append(self.expression(stmt.test, env))
            elif isinstance(stmt, ast.Expr):
                self.call(stmt.value, {"assume"})
                if bindings or assertions:
                    self.error(stmt, "assume must precede assignments and assertions")
                self.locate(stmt, f"{prefix}.assume.{len(assumptions)}")
                if not assumptions:
                    self.locate(stmt, "premise." + prefix, "defined.premise." + prefix)
                assumptions.append(self.expression(stmt.value.args[0], env, allow_invariant=True))
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                if assertions:
                    self.error(stmt, "Assignments must precede assertions")
                self.assignment(stmt, env, bindings, prefix)
            else:
                self.error(stmt, "Expected assume, a local assignment or assert")
        if not assertions:
            self.error(fn, f"@{kind} requires an assertion")
        item = {"name": fn.name, "variables": variables, "assume": assumptions, "lets": bindings}
        if len(assertions) > 1:
            item["assertions"] = assertions
            item["assert"] = " and ".join(f"({text})" for text in assertions)
        else:
            item["assert"] = assertions[0]
        if kind == "claim":
            self.spec.detectors[fn.name] = [prefix]
            self.spec["properties"].append(item)
        else:
            self.spec["witnesses"].append(item)

    def assignment(self, stmt, env, bindings, prefix):
        target = stmt.targets[0]
        value = self.expression(stmt.value, env)
        if isinstance(target, ast.Name):
            self.binding(target, target.id, env)
            bindings[target.id] = value
            self.locate(stmt, f"{prefix}.let.{target.id}")
            env[target.id] = self.tuple_type(stmt.value, env)
            return
        typ = self.tuple_type(stmt.value, env)
        if (not isinstance(target, ast.Tuple) or not typ or typ.kind != "tuple"
                or len(target.elts) != len(typ.args) or not target.elts
                or any(not isinstance(part, ast.Name) for part in target.elts)):
            self.error(target, "Unpacking needs named targets matching a fixed-length tuple")
        # Bind a call once, including when one of its projections is unused.
        temporary = f"__proof_tuple_{len(bindings)}"
        bindings[temporary] = value
        self.locate(stmt, f"{prefix}.let.{temporary}")
        for index, part in enumerate(target.elts):
            self.binding(part, part.id, env)
            bindings[part.id] = f"{temporary}[{index}]"
            env[part.id] = typ.args[index]
            self.locate(stmt, f"{prefix}.let.{part.id}")

    def tuple_type(self, node, env):
        """Only statically known tuple arities can safely lower to projections."""
        if isinstance(node, ast.Tuple):
            return Type("tuple", tuple(self.tuple_type(item, env) for item in node.elts))
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.Call) and node.func.id in self.source.signatures:
            return self.source.signatures[node.func.id][1]
        return None

    def mutation(self, fn, env, body, decorator):
        self.call(decorator, {"mutation"}, 1, "detects")
        target = self.reference(decorator.args[0], self.source.functions, "mutation target")
        refs = decorator.keywords[0].value
        if not isinstance(refs, ast.Tuple) or not refs.elts:
            self.error(refs, "detects must be a nonempty tuple of claims or contracts")
        detects = []
        for ref in refs.elts:
            if not isinstance(ref, ast.Name) or ref.id not in self.spec.detectors:
                self.error(ref, "Expected an earlier claim or contract with ensures")
            detects.extend(self.spec.detectors[ref.id])
        if len(detects) != len(set(detects)):
            self.error(refs, "Duplicate mutation detector")
        if len(body) != 1 or not isinstance(body[0], ast.Expr):
            self.error(fn, "A mutation must contain exactly one change")
        change = body[0].value
        self.call(change, {"change"}, 1, "to")
        parameters = self.source.signatures[target][0]
        for name, typ in env.items():
            if name not in self.source.locals[target] or parameters.get(name, typ) != typ:
                self.error(fn, f"Mutation parameter {name} does not match a binding in {target}")
        before = self.expression(change.args[0], env)
        after = self.expression(change.keywords[0].value, env)
        used = {node.id for node in ast.walk(change) if isinstance(node, ast.Name)}
        if env.keys() - used:
            self.error(fn, "Unused mutation parameters: " + ", ".join(sorted(env.keys() - used)))
        self.locate(change, f"mutation.{fn.name}")
        self.spec["mutations"].append(dict(name=fn.name, function=target,
                                          target=before, replacement=after, detects=detects))
