"""Run a full proof or independently cached stages against the same inputs."""

import json
from pathlib import Path
import shutil
import sys

import z3

from . import closure
from .checker import (Checker, _mutate, _unique_object, replay, sha256,
                      solver_identity, validate_requirements, verifier_identity)
from .diagnostics import location_for
from .model import Source, VerificationError
from .specification import parse_spec


KINDS = ("properties", "witnesses", "mutations")


def prepare_output(path):
    if path is not None:
        root = Path(path)
        root.mkdir(parents=True, exist_ok=True)
        (root / "receipt.json").unlink(missing_ok=True)
        (root / "result.json").unlink(missing_ok=True)
        return root


def _encode(value):
    # Binding order is significant for lets. Never sort the normalized model.
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _require(condition, message):
    if not condition:
        raise VerificationError(message)


class Proof:
    def __init__(self, source_path, spec_path, timeout_ms, inventory, *,
                 policy_module=None, hashes=None):
        _require(timeout_ms > 0, "Solver timeout must be positive")
        self.timeout_ms = timeout_ms
        source_bytes = Path(source_path).read_bytes()
        spec_bytes = Path(spec_path).read_bytes()
        self.source = Source(source_bytes.decode(), filename=str(source_path))
        self.spec = parse_spec(spec_bytes.decode(), self.source, str(spec_path),
                               policy_module=policy_module)
        validate_requirements(self.source, self.spec)
        self.declared = {kind: sorted(item["name"] for item in self.spec.get(kind, []))
                         for kind in KINDS}
        self.inventory = {}
        for kind in KINDS:
            names = inventory[kind]
            _require(all(isinstance(name, str) and name for name in names),
                     f"Required {kind} names must be nonempty strings")
            _require(len(set(names)) == len(names), f"Duplicate required {kind}")
            self.inventory[kind] = sorted(names)
        self.controls = {item["name"]: item for item in self.spec.get("mutations", [])}
        self.normalized = _encode(self.spec)
        self.hashes = hashes
        self.binding = {
            "source_sha256": sha256(source_bytes),
            "specification_sha256": sha256(spec_bytes),
            "normalized_sha256": sha256(self.normalized),
            "verifier_sha256": verifier_identity(),
            "solver": z3.get_version_string(), "solver_sha256": solver_identity(),
            "python": sys.version, "timeout_ms": timeout_ms,
            **{"required_" + kind: self.inventory[kind] for kind in KINDS},
        }
        if hashes is not None:
            self.binding["closure_sha256"] = closure.closure_digest(hashes)
        self.timings = {}

    def differences(self, exact=True):
        differences = []
        for kind in KINDS:
            required, declared = set(self.inventory[kind]), set(self.declared[kind])
            if required - declared:
                differences.append(f"Missing required {kind}: " + ", ".join(sorted(required - declared)))
            if exact and declared - required:
                differences.append(f"Unlisted {kind}: " + ", ".join(sorted(declared - required)))
        return differences

    def inventory_text(self):
        return ("\n".join(self.differences() or ["Reviewed inventory matches."])
                + "\n\nProposed inventory for review\n" + _encode(self.declared).decode())

    def _mutated(self, control):
        mutated = _mutate(self.source, control, self.spec)
        validate_requirements(mutated, self.spec)
        return mutated

    def _check(self, output, focus=None):
        checker = Checker(self.source, self.spec, output, self.timeout_ms)
        checks = checker.run(focus=focus)
        checker.describe_failures()
        self.timings["base"] = checker.timings
        return checks

    def _control(self, name, output, focused=False):
        control = self.controls[name]
        detects = control["detects"]
        checker = Checker(self._mutated(control), self.spec, output, self.timeout_ms)
        checks = checker.run(focus=detects if focused else None)
        self.timings["mutation." + name] = checker.timings
        failures = [item["name"] for item in checks if item["category"] == "proof"
                    and item["expected"] == "unsat" and item["actual"] == "sat"]
        killed = (bool(detects) and set(detects).issubset(failures)
                  and all(item["actual"] in ("sat", "unsat") for item in checks))
        result = replay(checker, detects) if killed else {"ok": False, "cases": []}
        return {"name": name, "ok": killed and result["ok"], "detected_by": failures,
                "detects": detects, "obligations": checks, "replay": result,
                "location": location_for(self.spec, "mutation." + name)}

    def _report(self, checks, controls, mode):
        return {"version": 2, "mode": mode, "ok": all(x["ok"] for x in checks + controls),
                "solver": "Z3 " + z3.get_version_string(),
                **{"required_" + kind: self.inventory[kind] for kind in KINDS},
                "obligations": checks, "mutations": controls}

    def verify(self, output, mode="full", focus=None):
        if mode in ("base", "full"):
            differences = self.differences(exact=self.hashes is not None)
            if differences:
                raise VerificationError("\n".join(differences) + "\nReview the [inventory] subtarget.")
        selected = None
        if mode == "focus":
            if focus in self.controls:
                selected = self.controls[focus]["detects"]
            elif focus in self.spec.detectors:
                selected = self.spec.detectors[focus]
            elif focus in self.declared["witnesses"]:
                selected = ["witness." + focus]
            else:
                raise VerificationError(f"Unknown focus {focus!r}. Set -c invariant.focus=<name>.\n"
                                        + self.inventory_text())
        else:
            _require(mode in ("check", "base", "full"), "Unsupported verification mode")
            for control in self.controls.values():
                self._mutated(control)  # Check every selector before any solver work.
        checks = self._check(output, selected)
        controls = []
        if all(item["ok"] for item in checks):
            names = self.controls if mode == "full" else (
                [focus] if mode == "focus" and focus in self.controls else [])
            for name in names:
                folder = output / "mutations" / name if output else None
                controls.append(self._control(name, folder, focused=mode == "focus"))
        report = self._report(checks, controls, mode)
        if output:
            if mode == "base" and report["ok"]:
                self._write_part(output, "base", checks)
            else:
                self._publish(output, report)
        return report

    def _publish(self, output, report, timings_path=None):
        data = _encode(report)
        (output / "report.json").write_bytes(data)
        (timings_path or output / "timings.json").write_bytes(_encode(self.timings))
        if report["mode"] != "full" or not report["ok"]:
            return
        (output / "requirements.json").write_bytes(self.normalized)
        receipt = {"version": 3, **self.binding, "report_sha256": sha256(data)}
        if self.hashes is not None:
            receipt["input_sha256"] = self.hashes
        (output / "receipt.json").write_bytes(_encode(receipt))

    def _write_part(self, output, name, result):
        (output / "timings.json").write_bytes(_encode(self.timings))
        (output / "result.json").write_bytes(_encode({
            "stage": name, "binding": self.binding, "result": result,
        }))

    def _read_part(self, path, stage):
        data = _read(path)
        _require(data["binding"] == self.binding and data["stage"] == stage,
                 f"Stale or mismatched verification stage {stage}")
        return data

    def _read_base(self, path):
        data = self._read_part(path, "base")
        checks = data["result"]
        names = {item["name"] for item in checks}
        _require(checks and len(names) == len(checks)
                 and all(item["ok"] is True and item["actual"] == item["expected"]
                         and item["expected"] in ("sat", "unsat") for item in checks),
                 "Duplicate or incomplete base obligations")
        for kind, prefix in (("properties", "property."), ("witnesses", "witness.")):
            _require(all({prefix + name, "premise." + prefix + name, "defined." + prefix + name} <= names
                         for name in self.declared[kind]),
                     "Missing base " + kind)
        return data

    def mutate(self, output, base, name):
        self._read_base(base)
        _require(name in self.controls, f"Unknown mutation {name}")
        control = self._control(name, output)
        report = self._report([], [control], "mutate")
        if control["ok"]:
            self._write_part(output, "mutation." + name, control)
        else:
            self._publish(output, report)
        return report

    def _copy_queries(self, folder, output, checks):
        hashes = closure.file_hashes(folder / "obligations")
        expected = {"obligations/" + key: value for key, value in hashes.items()}
        _require(len(expected) == len(checks)
                 and expected == {item["smt2"]: item["smt2_sha256"] for item in checks},
                 "Incomplete or changed solver artifacts")
        shutil.copytree(folder / "obligations", output / "obligations")
        self.timings.update(_read(folder / "timings.json"))

    def assemble(self, output, base, parts, *, timings_path=None):
        _require(not self.differences(), "Proof inventory changed during assembly")
        original = self._read_base(base / "result.json")
        checks = original["result"]
        self._copy_queries(base, output, checks)
        expected = [(item["name"], item["expected"]) for item in checks]
        folders = {path.name: path for path in parts}
        _require(len(folders) == len(parts) and folders.keys() == self.controls.keys(),
                 "Incomplete or duplicate mutation results")
        controls = []
        for name, spec in self.controls.items():
            folder = folders[name]
            data = self._read_part(folder / "result.json", "mutation." + name)
            control = data["result"]
            cases = control["replay"]["cases"]
            detects = spec["detects"]
            actual = [item["name"] for item in control["obligations"]
                      if item["actual"] == "sat" and item["expected"] == "unsat"]
            _require(control["name"] == name and control["ok"] is True
                     and control["replay"]["ok"] is True
                     and [case["obligation"] for case in cases] == detects
                     and all(case["counterexample"] is True for case in cases)
                     and control["detects"] == detects and set(detects).issubset(actual)
                     and control["detected_by"] == actual
                     and all(item["actual"] in ("sat", "unsat")
                             and item["ok"] is (item["expected"] == item["actual"])
                             for item in control["obligations"])
                     and [(item["name"], item["expected"]) for item in control["obligations"]] == expected,
                     f"Incomplete mutation or replay for {name}")
            self._copy_queries(folder, output / "mutations" / name, control["obligations"])
            controls.append(control)
        report = self._report(checks, controls, "full")
        self._publish(output, report, timings_path)
        return report
