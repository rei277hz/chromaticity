"""Shared machine proof evidence binds checked source and build closure only."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from verification.invariant_report import InvariantProofs, validate_bundle
from verification.packaging import package


def sha(data):
    return hashlib.sha256(data).hexdigest()


class SharedProofPackagingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tree = self.root / 'tree'
        self.evidence = self.root / 'evidence'
        self.inputs = self.evidence / '0/inputs'
        self.proof = self.evidence / '0/proof'
        self.output = self.root / 'out/product.zip'
        self.inventory = self.root / 'inventory.json'
        self.inventory.write_text('{"schema":1,"runtime_json":[]}')
        self.source = 'product/policy.py'
        self.entries = {self.source: b'VALUE = 1\n'}
        path = self.tree / self.source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.entries[self.source])
        self.report, self.receipt = self.make_evidence(self.evidence / '0')
        self.manifest = {
            'version': 2,
            'machines': {'fixture': {'path': '0', 'runtime_source': self.source}},
        }
        (self.evidence / 'manifest.json').write_text(json.dumps(self.manifest))

    def make_evidence(self, root, prefix=''):
        proof = root / 'proof'
        claim, witness, mutation = (prefix + name for name in ('current', 'admitted', 'stale'))
        detects = ['property.' + claim]
        inventory = {
            'version': 1,
            'properties': [claim],
            'witnesses': [witness],
            'mutations': [mutation],
        }
        requirements = {
            'properties': [{'name': claim}],
            'witnesses': [{'name': witness}],
            'mutations': [{'name': mutation, 'detects': detects}],
        }
        verifier = {
            'checker.py': b'# checker fixture\n',
            'evaluator.py': b'# verifier-only evaluator fixture\n',
        }
        fixtures = {
            'source.py': self.entries[self.source],
            'proof.py': f'@claim\ndef {claim}() -> None:\n    assert True\n'.encode(),
            'inventory.json': json.dumps(inventory).encode(),
            'solver/z3.whl': b'declared fixture wheel',
            **{'verifier/' + name: data for name, data in verifier.items()},
        }
        for name, data in fixtures.items():
            path = root / 'inputs' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        proof.mkdir(parents=True)
        normalized = json.dumps(requirements).encode()
        (proof / 'requirements.json').write_bytes(normalized)
        hashes = {name: sha(data) for name, data in fixtures.items()}
        required = {'required_' + k: inventory[k] for k in ('properties', 'witnesses', 'mutations')}

        def checks(directory, mutated=False):
            (directory / 'obligations').mkdir(parents=True)
            items = []
            for name, expected in [(detects[0], 'unsat'), ('witness.' + witness, 'sat')]:
                actual = 'sat' if mutated else expected
                path = 'obligations/' + name + '.smt2'
                query = f'; {name} {actual}\n(check-sat)\n'.encode()
                (directory / path).write_bytes(query)
                items.append({'name': name, 'expected': expected, 'actual': actual,
                              'ok': expected == actual, 'smt2': path, 'smt2_sha256': sha(query)})
            return items

        report = {
            'version': 2,
            'mode': 'full',
            'ok': True,
            **required,
            'obligations': checks(proof),
            'mutations': [{
                'name': mutation, 'ok': True, 'detects': detects, 'detected_by': detects,
                'obligations': checks(proof / 'mutations' / mutation, mutated=True),
                'replay': {'ok': True, 'cases': [{'obligation': detects[0], 'counterexample': True}]},
            }],
        }
        receipt = {
            'version': 3,
            'source_sha256': hashes['source.py'],
            'specification_sha256': hashes['proof.py'],
            'normalized_sha256': sha(normalized),
            'verifier_sha256': {
                name.removeprefix('verifier/'): value
                for name, value in hashes.items() if name.startswith('verifier/')
            },
            'input_sha256': hashes,
            'closure_sha256': sha(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()),
            **required,
        }
        self.write_report(proof, report, receipt)
        return report, receipt

    @staticmethod
    def write_report(proof, report, receipt):
        data = json.dumps(report).encode()
        (proof / 'report.json').write_bytes(data)
        receipt['report_sha256'] = sha(data)
        (proof / 'receipt.json').write_text(json.dumps(receipt))

    def build(self):
        package(self.tree, self.output, inventory_path=self.inventory,
                proof_requirement=InvariantProofs(self.evidence))

    def rejected(self):
        self.output.parent.mkdir(exist_ok=True)
        stale = [self.output, self.output.parent / 'package-report.json',
                 self.output.parent / '.product.zip.candidate']
        for path in stale:
            path.write_text('stale')
        with self.assertRaises((ValueError, OSError)):
            self.build()
        for path in stale:
            self.assertFalse(path.exists())

    def test_accepted_evidence_is_external_and_deterministic(self):
        self.build()
        first = self.output.read_bytes()
        self.build()
        self.assertEqual(first, self.output.read_bytes())
        report = json.loads((self.output.parent / 'package-report.json').read_text())
        self.assertEqual(set(report['machine_proofs']), {'fixture'})
        self.assertEqual(report['machine_proofs']['fixture']['closure_sha256'],
                         self.receipt['closure_sha256'])
        self.assertNotIn('validator', report['machine_proofs']['fixture'])

    def test_each_proof_input_and_closure_byte_is_bound(self):
        for path in self.inputs.rglob('*'):
            if not path.is_file():
                continue
            before = path.read_bytes()
            with self.subTest(path=path.relative_to(self.inputs)):
                path.write_bytes(before + b'changed')
                self.rejected()
            path.write_bytes(before)

    def test_shipped_policy_source_is_bound_to_proof(self):
        path = self.tree / self.source
        before = path.read_bytes()
        path.write_bytes(before + b'CHANGED = True\n')
        self.rejected()
        path.write_bytes(before)
        self.build()

    def test_one_source_can_back_distinct_requirement_sets(self):
        self.make_evidence(self.evidence / '1', prefix='another_')
        self.manifest['machines']['fixture_second'] = {
            'path': '1', 'runtime_source': self.source,
        }
        (self.evidence / 'manifest.json').write_text(json.dumps(self.manifest))

        accepted = validate_bundle(self.evidence, self.entries)
        self.assertEqual(set(accepted), {'fixture', 'fixture_second'})
        self.build()

        descriptor = self.manifest['machines']['fixture_second']
        previous = descriptor['path']
        descriptor['path'] = '0'
        (self.evidence / 'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'Duplicate proof machine evidence prefix'):
            validate_bundle(self.evidence, self.entries)
        descriptor['path'] = previous

    def test_old_validator_manifest_is_rejected(self):
        self.manifest['version'] = 1
        self.manifest['machines']['fixture']['runtime_contracts'] = 'product/_policy_contracts.py'
        (self.evidence / 'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'Unsupported proof-only manifest'):
            validate_bundle(self.evidence, self.entries)

    def test_failed_missing_unknown_and_unreplayed_evidence_reject(self):
        baseline = copy.deepcopy(self.report)
        updates = [
            lambda r: r.update(ok=False),
            lambda r: r.update(mode='check'),
            lambda r: r.update(mode='focus'),
            lambda r: r['obligations'].pop(),
            lambda r: r['obligations'][0].update(actual='unknown'),
            lambda r: r['mutations'][0].pop('replay'),
            lambda r: r['mutations'][0]['replay']['cases'].clear(),
            lambda r: r['mutations'][0]['replay']['cases'][0].update(counterexample=False),
            lambda r: r['mutations'][0]['obligations'].pop(),
            lambda r: r['mutations'][0]['obligations'][0].update(actual='unknown'),
            lambda r: r['mutations'][0].update(detected_by=[]),
            lambda r: r.update(required_properties=[]),
            lambda r: r['mutations'].append(copy.deepcopy(r['mutations'][0])),
        ]
        for update in updates:
            self.report = copy.deepcopy(baseline)
            update(self.report)
            self.write_report(self.proof, self.report, self.receipt)
            self.rejected()
        self.report = baseline
        self.write_report(self.proof, self.report, self.receipt)
        self.build()

    def test_changed_normalized_model_or_solver_artifacts_reject(self):
        for path in [self.proof / 'requirements.json', *self.proof.rglob('*.smt2')]:
            with self.subTest(path=path):
                before = path.read_bytes()
                path.write_bytes(before + b' ')
                self.rejected()
                path.unlink()
                self.rejected()
                path.write_bytes(before)
        self.build()

    def test_extra_input_duplicate_key_and_symlink_reject(self):
        extra = self.inputs / 'untracked.py'
        extra.write_text('pass\n')
        self.rejected()
        extra.unlink()
        receipt_path = self.proof / 'receipt.json'
        before = receipt_path.read_bytes()
        receipt_path.write_bytes(before[:-1] + b', "version": 2}')
        self.rejected()
        receipt_path.write_bytes(before)
        source = self.inputs / 'source.py'
        before = source.read_bytes()
        source.unlink()
        source.symlink_to(self.tree / self.source)
        self.rejected()
        source.unlink()
        source.write_bytes(before)
        original = self.proof.with_name('original-proof')
        self.proof.rename(original)
        self.proof.symlink_to(original, target_is_directory=True)
        self.rejected()
        self.proof.unlink()
        original.rename(self.proof)

    def test_solver_checker_and_evaluator_remain_build_only(self):
        for name in ['invariant/verification/checker.py',
                     'invariant/verification/evaluator.py',
                     'proofs/current.py', 'policy_proof.py', 'invariant_spec.py',
                     'invariant/lifecycle.inv', 'z3/__init__.py']:
            path = self.tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('pass\n')
            self.rejected()
            path.unlink()
        (self.tree / 'policy.py').write_text('from invariant_spec import claim\n')
        self.rejected()


if __name__ == '__main__':
    unittest.main()
