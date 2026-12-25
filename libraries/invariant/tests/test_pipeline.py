"""The edit loop never authorizes packaging. Only complete, matching stages can."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import z3

from invariant.verification.cli import main
from invariant.verification.model import VerificationError
from invariant.verification.pipeline import Proof, prepare_output

from .test_specification import PROOF, SOURCE


INVENTORY = {
    "properties": ["no_duplicate"],
    "witnesses": ["starts"],
    "mutations": ["permit_duplicate"],
}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "example.py"
        self.spec = self.root / "example_proof.py"
        self.source.write_text(SOURCE)
        self.spec.write_text(PROOF)

    def proof(self, inventory=INVENTORY, *, timeout=5000):
        return Proof(self.source, self.spec, timeout, inventory,
                     policy_module="src.policy.example", hashes={"fixture": "identity"})

    def run_cli(self, *args, success=True):
        output = self.root / "diagnostics"
        output.mkdir(exist_ok=True)
        for name in ("receipt.json", "result.json"):
            (output / name).write_text("stale")
        messages = StringIO()
        with redirect_stdout(messages), redirect_stderr(messages):
            code = main([str(self.source), str(self.spec), "--output", str(output), *args])
        self.assertEqual(code, 0 if success else 1, messages.getvalue())
        self.assertFalse((output / "receipt.json").exists())
        self.assertFalse((output / "result.json").exists())
        return messages.getvalue()

    def test_focus_selects_claim_witness_contract_or_control_with_its_detectors(self):
        for focus, expected in (
            ("no_duplicate", {"property.no_duplicate"}),
            ("starts", {"witness.starts"}),
            ("step_contract", {"contract.step.0"}),
            ("permit_duplicate", {"property.no_duplicate", "contract.step.0"}),
        ):
            with self.subTest(focus=focus):
                self.run_cli("--mode", "focus", "--focus", focus)
                report = json.loads((self.root / "diagnostics/report.json").read_text())
                self.assertEqual(report["mode"], "focus")
                names = {item["name"] for item in report["obligations"]}
                self.assertEqual({name for name in names if not name.startswith(("defined.", "premise."))},
                                 expected)
                if focus == "permit_duplicate":
                    control, = report["mutations"]
                    self.assertEqual(set(control["detects"]), expected)
                    self.assertTrue(control["replay"]["ok"])
                else:
                    self.assertEqual(report["mutations"], [])
        self.assertIn("Unknown focus", self.run_cli("--mode", "focus", "--focus", "typo", success=False))

    def test_quick_check_validates_selectors_without_running_mutations(self):
        self.run_cli("--mode", "check")
        report = json.loads((self.root / "diagnostics/report.json").read_text())
        self.assertEqual(report["mutations"], [])
        self.assertIn("preserve.start.valid", [item["name"] for item in report["obligations"]])
        self.spec.write_text(PROOF.replace("change(not state.busy", "change(state.busy"))
        self.assertIn("0 matches", self.run_cli("--mode", "check", success=False))

    def test_inventory_difference_is_advisory_during_editing_and_strict_at_base(self):
        message = self.run_cli("--mode", "inventory", "--require-property", "old")
        self.assertIn("Missing required properties: old", message)
        self.assertIn("Unlisted properties: no_duplicate", message)
        self.assertIn("Unlisted mutations: permit_duplicate", message)
        self.assertEqual(self.spec.read_text(), PROOF)
        changed = self.proof(dict(INVENTORY, properties=["old"]))
        self.assertTrue(changed.verify(None, mode="check")["ok"])
        with self.assertRaisesRegex(VerificationError, "Missing required properties"):
            changed.verify(None, mode="base")

    def stages(self):
        proof = self.proof()
        base = prepare_output(self.root / "base")
        part = prepare_output(self.root / "permit_duplicate")
        self.assertTrue(proof.verify(base, mode="base")["ok"])
        self.assertTrue(self.proof().mutate(part, base / "result.json", part.name)["ok"])
        for path in (base, part):
            self.assertFalse((path / "receipt.json").exists())
        return base, part

    def test_assembled_proof_matches_full_check_and_separates_timing_data(self):
        base, part = self.stages()
        output = prepare_output(self.root / "assembled")
        timings = self.root / "timings.json"
        report = self.proof().assemble(output, base, [part], timings_path=timings)
        full = self.proof().verify(prepare_output(self.root / "full"))
        # Z3 assigns fresh local names to shared SMT subexpressions. Check
        # each file against its own digest and solver outcome, then compare
        # the two runs' semantic reports, including the concrete replays.
        for root, result in ((output, report), (self.root / "full", full)):
            mutation, = result["mutations"]
            for folder, checks in ((root, result["obligations"]),
                                   (root / "mutations" / part.name, mutation["obligations"])):
                for check in checks:
                    query = (folder / check["smt2"]).read_bytes()
                    self.assertEqual(sha256(query).hexdigest(), check.pop("smt2_sha256"))
                    solver = z3.Solver()
                    solver.from_string(query.decode())
                    self.assertEqual(str(solver.check()), check["actual"])
        self.assertEqual(report, full)
        self.assertEqual(set(json.loads(timings.read_text())), {"base", "mutation.permit_duplicate"})
        self.assertFalse((output / "timings.json").exists())
        self.assertTrue((output / "receipt.json").is_file())
        self.assertEqual(json.loads((output / "requirements.json").read_text()), self.proof().spec)

    def test_rejects_stale_missing_duplicate_or_unreplayed_stages(self):
        base, part = self.stages()
        for index, parts in enumerate(([], [part, part])):
            output = prepare_output(self.root / f"missing-{index}")
            with self.assertRaisesRegex(VerificationError, "Incomplete or duplicate"):
                self.proof().assemble(output, base, parts)
            self.assertFalse((output / "receipt.json").exists())
        with self.assertRaisesRegex(VerificationError, "mismatched verification stage"):
            self.proof(timeout=4000).assemble(prepare_output(self.root / "stale"), base, [part])
        path = part / "result.json"
        stage = json.loads(path.read_text())
        stage["result"]["replay"]["cases"].pop()
        path.write_text(json.dumps(stage))
        output = prepare_output(self.root / "unreplayed")
        with self.assertRaisesRegex(VerificationError, "Incomplete mutation or replay"):
            self.proof().assemble(output, base, [part])
        self.assertFalse((output / "receipt.json").exists())

    def test_assembly_binds_every_base_and_mutation_query(self):
        base, part = self.stages()
        for folder in (base, part):
            with self.subTest(stage=folder.name):
                query = next((folder / "obligations").glob("*.smt2"))
                original = query.read_bytes()
                query.write_bytes(original + b" ")
                output = prepare_output(self.root / ("altered-" + folder.name))
                with self.assertRaisesRegex(VerificationError, "changed solver artifacts"):
                    self.proof().assemble(output, base, [part])
                self.assertFalse((output / "receipt.json").exists())
                query.write_bytes(original)

    def test_surviving_mutation_keeps_diagnostics_without_authorizing_assembly(self):
        self.spec.write_text(PROOF.replace("to=event.kind", "to=not state.busy and event.kind"))
        base = prepare_output(self.root / "base")
        part = prepare_output(self.root / "permit_duplicate")
        self.proof().verify(base, mode="base")
        report = self.proof().mutate(part, base / "result.json", part.name)
        self.assertFalse(report["ok"])
        self.assertEqual(report, json.loads((part / "report.json").read_text()))
        self.assertFalse((part / "result.json").exists())
        self.assertFalse((part / "receipt.json").exists())
