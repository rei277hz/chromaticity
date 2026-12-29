"""Buck actions and interactive diagnostics for static Python proofs."""

import argparse
import json
from pathlib import Path
import sys

import z3

from . import closure
from .checker import solver_identity
from .diagnostics import format_failures
from .model import VerificationError
from .pipeline import Proof, prepare_output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a policy against a Python proof module")
    parser.add_argument("source", type=Path)
    parser.add_argument("specification", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--require-property", action="append", default=[], dest="properties")
    parser.add_argument("--require-witness", action="append", default=[], dest="witnesses")
    parser.add_argument("--require-mutation", action="append", default=[], dest="mutations")
    parser.add_argument("--input-closure")
    parser.add_argument("--policy-module")
    parser.add_argument("--mode", default="full", choices=(
        "full", "base", "mutate", "assemble", "check", "focus", "inventory"))
    parser.add_argument("--base", type=Path)
    parser.add_argument("--part", action="append", type=Path, default=[])
    parser.add_argument("--mutation")
    parser.add_argument("--focus")
    parser.add_argument("--timings-output", type=Path)
    args = parser.parse_args(argv)
    try:
        output = prepare_output(args.output)
    except OSError as error:
        print(f"Cannot prepare proof output: {error}", file=sys.stderr)
        return 1
    try:
        inventory = {kind: getattr(args, kind) for kind in ("properties", "witnesses", "mutations")}
        hashes = None
        if args.input_closure:
            hashes = closure.validate(args.input_closure, args.source, args.specification,
                                      **inventory, verifier_dir=Path(__file__).parent,
                                      solver_hashes=solver_identity())
        if args.mode in ("base", "mutate", "assemble") and hashes is None:
            raise VerificationError("Buck proof stages require an input closure")
        proof = Proof(args.source, args.specification, args.timeout_ms, inventory,
                      policy_module=args.policy_module, hashes=hashes)
        if args.mode == "inventory":
            summary = proof.inventory_text()
            (output / "inventory.txt").write_text(summary)
            print(summary, end="")
            return 0
        if args.mode in ("mutate", "assemble") and args.base is None:
            raise VerificationError("Missing base proof")
        if args.mode == "mutate":
            report = proof.mutate(output, args.base, args.mutation)
        elif args.mode == "assemble":
            report = proof.assemble(output, args.base, args.part, timings_path=args.timings_output)
        else:
            report = proof.verify(output, args.mode, args.focus)
    except (ValueError, KeyError, TypeError, SyntaxError, OSError, z3.Z3Exception) as error:
        (output / "receipt.json").unlink(missing_ok=True)
        report = {"version": 2, "mode": args.mode, "ok": False, "error": str(error)}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{args.specification}: verification failed: {error}", file=sys.stderr)
        return 1
    if not report["ok"]:
        print(format_failures(report), file=sys.stderr)
        return 1
    print(f"{args.mode}: verified {len(report['obligations'])} obligations and "
          f"{len(report['mutations'])} mutation controls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
