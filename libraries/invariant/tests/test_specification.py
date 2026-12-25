"""Proof language tests exercise the AST frontend without importing any proof."""

import unittest

from invariant.verification.checker import Checker, validate_requirements
from invariant.verification.model import Source, VerificationError
from invariant.verification.specification import parse_spec


SOURCE = """from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class State:
    busy: bool

@dataclass(frozen=True)
class Event:
    kind: Literal['start', 'stop']

@dataclass(frozen=True)
class Effects:
    start: bool

def new() -> State:
    return State(False)

def step(state: State, event: Event) -> tuple[State, Effects]:
    allowed = not state.busy and event.kind == 'start'
    return State(event.kind == 'start'), Effects(allowed)
"""

PROOF = '''"""Lifecycle example."""
from invariant_spec import (
    machine, invariant, contract, requires, ensures, claim, witness, assume, mutation, change,
)
from src.policy.example import State, Event, Effects, new, step

machine(State, Event, step, initializers=(new,))

@invariant
def valid(state: State) -> bool:
    return state.busy in (True, False)

@contract(step)
def step_contract(state: State, event: Event, result: tuple[State, Effects]) -> None:
    requires(valid(state))
    ensures(not state.busy or not result[1].start)

@claim
def no_duplicate(before: State, event: Event) -> None:
    assume(valid(before))
    assume(before.busy)
    after, effects = step(before, event)
    assert not effects.start
    assert after.busy == (event.kind == "start")

@witness
def starts() -> None:
    action = step(new(), Event("start"))
    assert action[0].busy
    assert action[1].start

@mutation(step, detects=(no_duplicate, step_contract))
def permit_duplicate(state: State, event: Event) -> None:
    change(not state.busy and event.kind == 'start', to=event.kind == 'start')
'''


class SpecificationTests(unittest.TestCase):
    def setUp(self):
        self.source = Source(SOURCE)

    def parse(self, proof=PROOF, **options):
        return parse_spec(proof, self.source, "example_proof.py", **options)

    def test_typed_declarations_lower_to_checkable_obligations(self):
        spec = self.parse(policy_module="src.policy.example")
        self.assertEqual(spec.policy_module, "src.policy.example")
        self.assertEqual(spec["description"], "Lifecycle example.")
        self.assertEqual(spec["contracts"]["step"]["requires"], [spec["invariants"]["valid"]])
        claim, = spec["properties"]
        self.assertEqual(claim["variables"], {"before": "State", "event": "Event"})
        self.assertEqual(claim["assume"], ["before.busy in (True, False)", "before.busy"])
        self.assertEqual(list(claim["lets"].values()).count("step(before, event)"), 1)
        self.assertEqual(claim["assertions"], [
            "not effects.start", "after.busy == (event.kind == 'start')"])
        self.assertEqual(claim["assert"], "(not effects.start) and (after.busy == (event.kind == 'start'))")
        self.assertEqual(spec["mutations"][0]["detects"], ["property.no_duplicate", "contract.step.0"])
        validate_requirements(self.source, spec)
        self.assertTrue(all(item["ok"] for item in Checker(self.source, spec).run()))

    def test_locations_refer_to_authored_proof(self):
        spec = self.parse()
        for name, statement in (
            ("require.step.0", "requires(valid"),
            ("contract.step.0", "ensures(not"),
            ("property.no_duplicate.assume.1", "assume(before"),
            ("property.no_duplicate.let.effects", "after, effects"),
            ("property.no_duplicate.1", "assert after"),
            ("witness.starts", "assert action[0]"),
            ("mutation.permit_duplicate", "change(not"),
            ("init.new.valid", "return state.busy"),
            ("preserve.start.valid", "return state.busy"),
        ):
            with self.subTest(name=name):
                line = next(i for i, text in enumerate(PROOF.splitlines(), 1) if text.strip().startswith(statement))
                self.assertEqual(spec.locations[name], {"file": "example_proof.py", "line": line, "column": 5})

    def test_mutation_can_reference_source_locals_and_all_contract_clauses(self):
        proof = PROOF.replace("@claim", "    ensures(result[0].busy == (event.kind == 'start'))\n\n@claim")
        proof = proof[:proof.index("def permit_duplicate")] + """def always(allowed: bool) -> None:
    change(allowed, to=True)
"""
        spec = self.parse(proof)
        self.assertEqual(spec["mutations"][0]["detects"],
                         ["property.no_duplicate", "contract.step.0", "contract.step.1"])

    def test_proof_never_runs_module_code_or_follows_imports(self):
        for extra in ("import os", "from sys import exit", "from src.other import new",
                      "from src.policy.example import *", "from invariant_spec import claim as alias",
                      "from .src.policy.example import new", "raise SystemExit(1)", "exit(1)"):
            with self.subTest(extra=extra), self.assertRaisesRegex(
                    VerificationError, r"example_proof.py:1:\d+"):
                self.parse(extra + "\n" + PROOF, policy_module="src.policy.example")
        with self.assertRaisesRegex(VerificationError, "src.other"):
            self.parse(policy_module="src.other")

    def test_marker_and_policy_imports_cannot_substitute_for_each_other(self):
        source = Source(SOURCE + "\ndef claim() -> bool:\n    return True\n")
        substituted = PROOF.replace("ensures, claim,", "ensures,").replace("new, step", "new, step, claim")
        with self.assertRaisesRegex(VerificationError, "explicitly imported claim"):
            parse_spec(substituted, source)
        with self.assertRaisesRegex(VerificationError, "unimported name claim"):
            parse_spec(PROOF.replace("assert not effects.start", "assert claim()"), source)

    def test_string_labels_and_nested_annotations(self):
        proof = PROOF.replace("from invariant_spec", "from typing import Literal\nfrom invariant_spec")
        self.parse(proof.replace("def starts()", "def starts(value: tuple[Literal['a', 'b'], State])"))
        for annotation in ("tuple['State']", "tuple[Literal[[]]]", "Optional[bool]"):
            with self.subTest(annotation=annotation), self.assertRaisesRegex(
                    VerificationError, r"example_proof.py:\d+:\d+:"):
                self.parse(proof.replace("def starts()", f"def starts(value: {annotation})"))

    def test_bad_declarations_fail_at_the_proof_location(self):
        for original, invalid in (
            ("machine, invariant", "invariant"),
            ("new, step", "new, missing"),
            ("(new,)", "()"),
            ("(new,)", "(new, new)"),
            ("@invariant", "@claim\n@invariant"),
            ("def starts()", "def valid()"),
            ("before: State", "before"),
            ("before: State", "before: Unbound"),
            ("before: State", "before: State = new()"),
            ("result: tuple[State, Effects]", "result: bool"),
            ("requires(valid(state))", "requires(result[0].busy)"),
            ("assume(valid(before))", "assume(valid(event))"),
            ("assume(valid(before))", "assume(valid(new()))"),
            ("after, effects", "after, effects, extra"),
            ("after, effects", "after, before"),
            ("after, effects", "after, *effects"),
            ("assert not effects.start", "assume(before.busy)"),
            ("assert not effects.start", "assert bool(effects.start)"),
            ("assert not effects.start", "assert effects.__class__"),
            ("assert not effects.start", "assert effects.start, 'message'"),
            ("assert after.busy", "late = after.busy"),
            ("assert not effects.start", "assert all(x for x in ())"),
            ("no_duplicate, step_contract", "starts,"),
            ("no_duplicate, step_contract", "no_duplicate, no_duplicate"),
            ("state: State, event: Event) -> None", "state: bool, event: Event) -> None"),
            ("to=event.kind == 'start'", "to=undeclared"),
            ("to=event.kind == 'start'", "event.kind == 'start'"),
            ("change(not", "change((not"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(
                    VerificationError, r"example_proof.py:\d+:\d+:"):
                self.parse(PROOF.replace(original, invalid))
