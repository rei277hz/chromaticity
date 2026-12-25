"""Focused checks stay independent and explain failures without proof artifacts."""

import unittest
from unittest.mock import patch

from invariant.verification.checker import Checker, _mutate, replay, validate_requirements
from invariant.verification.diagnostics import format_failures
from invariant.verification.model import Source, VerificationError
from invariant.verification.specification import parse_spec


SOURCE = """from dataclasses import dataclass

@dataclass(frozen=True)
class State:
    count: int

@dataclass(frozen=True)
class Event:
    add: int

@dataclass(frozen=True)
class Effects:
    ready: bool

def start() -> State:
    return State(0)

def step(state: State, event: Event) -> tuple[State, Effects]:
    return State(state.count + event.add), Effects(event.add > 0)

def divide(value: int) -> int:
    return 1 // value
"""

PROOF = """from invariant_spec import machine, claim, witness, contract, assume, ensures
from src.counter import State, Event, Effects, start, step, divide

machine(State, Event, step, initializers=(start,))

@contract(start)
def initial(result: State) -> None:
    ensures(result.count == 0)
    ensures(result.count == 1)

@claim
def wrong(event: Event) -> None:
    assume(event.add == 2)
    current, effects = step(start(), event)
    assert effects.ready
    assert current.count == 1

@witness
def incompatible(x: int) -> None:
    assert x == 1
    assert x == 2

@claim
def unsafe(x: int) -> None:
    assert x != 0
    assert divide(x) == 1

@claim
def impossible(x: int) -> None:
    assume(x > 0)
    assume(x < 0)
    assert True
"""


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.source = Source(SOURCE, filename="counter.py")
        self.proof = parse_spec(PROOF, self.source, filename="counter_proof.py")
        validate_requirements(self.source, self.proof)
        self.checker = Checker(self.source, self.proof)

    def test_single_claim_focus_and_concrete_replay(self):
        obligations = self.checker.run(focus="property.wrong")
        self.assertEqual([item["name"] for item in obligations],
                         ["premise.property.wrong", "defined.property.wrong", "property.wrong"])
        self.assertEqual(set(self.checker.timings), self.checker.names)
        self.assertTrue(all(value >= 0 for value in self.checker.timings.values()))
        self.assertTrue(all("timings" not in item for item in obligations))
        self.checker.describe_failures()
        failed = obligations[-1]
        self.assertEqual([part["actual"] for part in failed["components"]], ["unsat", "sat"])
        case, = failed["replay"]["cases"]
        self.assertEqual(case["failed_assertions"], [1])
        detail = format_failures({"obligations": obligations})
        self.assertTrue(detail.startswith("counter_proof.py:16:5 property.wrong:"))
        self.assertIn("Assertion 2: current.count == 1", detail)
        self.assertIn("Reproduced with the Python policy (assertion 2)", detail)
        self.assertIn("Event(add=2)", detail)
        self.assertIn("current=State(count=2)", detail)

    def test_replay_identifies_only_assertions_failed_by_the_displayed_input(self):
        proof = parse_spec(PROOF + """
@claim
def separate(x: int) -> None:
    assert x != 0
    assert x == 0
    assert x > 0
""", self.source, "separate.py")
        checker = Checker(self.source, proof)
        obligations = checker.run(focus="property.separate")
        checker.describe_failures()
        detail = format_failures({"obligations": obligations})
        self.assertIn("Assertion 2: x == 0", detail)
        self.assertIn("Reproduced with the Python policy (assertions 1, 3)", detail)
        self.assertIn("Inputs x=0", detail)

    def test_multiple_assertions_do_not_guard_each_other(self):
        obligations = self.checker.run(focus="property.unsafe")
        failed = next(item for item in obligations if item["name"] == "defined.property.unsafe")
        self.assertFalse(failed["ok"])
        detail = format_failures({"obligations": obligations})
        self.assertIn("unsafe evaluation", detail)
        self.assertIn("counter.py:22:12 division by zero", detail)
        # Force the first assertion to fail in a concrete replay. Even then
        # the second assertion must be evaluated and raise on a zero input.
        self.proof["properties"][1]["assume"] = ["x == 0"]
        checker = Checker(self.source, self.proof)
        checker.run(focus="property.unsafe")
        result = replay(checker, ["property.unsafe"])
        self.assertFalse(result["ok"])
        self.assertIn("ZeroDivisionError", result["reason"])

    def test_joint_witness_and_nonvacuity(self):
        obligations = self.checker.run(focus={"witness.incompatible", "property.impossible"})
        self.assertFalse(any(item["name"].startswith("contract.") for item in obligations))
        failures = {item["name"] for item in obligations if not item["ok"]}
        self.assertEqual(failures, {"premise.property.impossible", "witness.incompatible"})
        detail = format_failures({"obligations": obligations})
        self.assertIn("contradictory premises", detail)
        self.assertIn("unreachable witness", detail)

    def test_tuple_projection_and_witness_assertions_are_unconditional(self):
        proof = parse_spec(PROOF + """
@witness
def hazard(event: Event) -> None:
    updated, effects = step(start(), event)
    assert effects.ready
    assert 1 // updated.count == 1
""", self.source, "hazard.py")
        for focus in (None, "witness.hazard"):
            with self.subTest(focus=focus):
                checks = Checker(self.source, proof).run(focus=focus)
                by_name = {item["name"]: item for item in checks}
                self.assertTrue(by_name["witness.hazard"]["ok"])
                failure = by_name["defined.witness.hazard"]
                self.assertFalse(failure["ok"])
                location = proof.locations["witness.hazard.1"]
                self.assertIn(f"hazard.py:{location['line']}:5 division by zero",
                              format_failures({"obligations": [failure]}))

    def test_focused_contract_has_safety_and_replay(self):
        obligations = self.checker.run(focus="contract.start.1")
        self.assertEqual([item["name"] for item in obligations],
                         ["premise.start", "defined.start", "contract.start.1"])
        self.checker.describe_failures()
        self.assertIn("result=State(count=0)", format_failures({"obligations": obligations}))

    def test_focus_rejects_unknown_or_empty_selection(self):
        for focus in (set(), "property.typo", {"contract.start.0", "witness.typo"}):
            with self.subTest(focus=focus), self.assertRaisesRegex(VerificationError, "focus"):
                self.checker.run(focus=focus)

    def test_replay_disagreement_cannot_turn_failure_into_success(self):
        obligations = self.checker.run(focus="property.wrong")
        with patch("invariant.verification.evaluator.Evaluator.expression", return_value=True):
            self.checker.describe_failures()
        self.assertFalse(obligations[-1]["ok"])
        self.assertIn("Replay failed", format_failures({"obligations": obligations}))

    def test_inconsistent_legacy_assertion_is_rejected(self):
        self.proof["properties"][0]["assert"] = "True"
        with self.assertRaisesRegex(VerificationError, "Inconsistent assertion"):
            validate_requirements(self.source, self.proof)

    def test_selector_diagnostics_include_matches(self):
        mutation = dict(function="step", name="duplicate", replacement="0", target="event.add")
        with self.assertRaisesRegex(VerificationError, r"duplicate.*step.*event.add.*2 matches.*counter.py:19"):
            _mutate(self.source, mutation, self.proof)
        mutation["target"] = "event.add + 1"
        with self.assertRaisesRegex(VerificationError, r"0 matches.*counter.py:18"):
            _mutate(self.source, mutation, self.proof)

    def test_invalid_code_and_proof_expression_report_origins(self):
        with self.assertRaisesRegex(VerificationError, r"counter.py:22:12.*Unsupported binary"):
            Source(SOURCE.replace("1 // value", "1 / value"), filename="counter.py")
        invalid = parse_spec(PROOF.replace("current.count", "current.unknown"),
                             self.source, filename="bad.py")
        with self.assertRaisesRegex(VerificationError, r"bad.py:16:5.*property.wrong.*unknown"):
            Checker(self.source, invalid).run(focus="property.wrong")

    def test_solver_and_mutation_errors_remain_distinct(self):
        timeout = dict(name="property.slow", ok=False, actual="unknown", expected="unsat",
                       reason="timeout")
        mutant = dict(name="lost_guard", ok=False, detects=["property.slow"],
                      obligations=[timeout], replay={"ok": False, "reason": "missing model"})
        detail = format_failures({"obligations": [timeout], "mutations": [mutant]})
        self.assertIn("solver inconclusive: timeout", detail)
        self.assertIn("Missing counterexamples for property.slow", detail)
        self.assertIn("Replay failed: missing model", detail)

    def test_inconclusive_assertion_before_counterexample(self):
        components = [
            dict(index=0, actual="unknown", reason="timeout", expression="x > 0",
                 location=dict(file="mixed.py", line=4, column=5)),
            dict(index=1, actual="sat", expression="x == 0",
                 location=dict(file="mixed.py", line=5, column=5)),
        ]
        failure = dict(name="property.mixed", ok=False, actual="sat", expected="unsat",
                       components=components, location=components[0]["location"])
        detail = format_failures({"obligations": [failure]})
        self.assertTrue(detail.startswith("mixed.py:5:5 property.mixed: counterexample"))
        self.assertIn("Assertion 1: x > 0 (solver inconclusive: timeout)", detail)
