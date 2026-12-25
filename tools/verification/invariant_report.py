"""Build-only validation of shared Invariant proofs against shipped bytes."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat


@dataclass(frozen=True)
class InvariantProofs:
    root: Path


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError('Duplicate proof evidence key: ' + name)
        result[name] = value
    return result


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Proof evidence must be a regular file: ' + str(path))
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=_object), data


def _path(name):
    if type(name) is not str or not name:
        raise ValueError('Invalid proof path')
    value = PurePosixPath(name)
    if value.is_absolute() or '..' in value.parts or '\\' in name or ':' in name or value.as_posix() != name:
        raise ValueError('Unsafe proof path: ' + name)
    return value


def _hashes(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Proof inputs must be a regular directory')
    result = {}
    for path in sorted(root.rglob('*')):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError('Non-regular proof input')
        result[path.relative_to(root).as_posix()] = _digest(path.read_bytes())
    return result


def _names(values, label):
    if type(values) is not list or any(type(name) is not str or not name for name in values):
        raise ValueError('Invalid ' + label + ' inventory')
    if values != sorted(set(values)):
        raise ValueError('Unsorted or duplicate ' + label + ' inventory')
    return values


def _queries(root, checks):
    hashes = _hashes(root / 'obligations')
    required = {'obligations/' + name: digest for name, digest in hashes.items()}
    if (len(checks) != len(required)
            or {item.get('smt2'): item.get('smt2_sha256') for item in checks} != required):
        raise ValueError('Missing, extra or changed solver queries')


def _mutation(root, control, spec, base):
    name = control['name']
    if not name.isidentifier():
        raise ValueError('Invalid mutation name')
    obligations = control.get('obligations', [])
    if ([(item.get('name'), item.get('expected')) for item in obligations] != base
            or any(item.get('actual') not in ('sat', 'unsat')
                   or item.get('ok') is not (item['expected'] == item['actual'])
                   for item in obligations)):
        raise ValueError('Mutation proof coverage differs from base')
    _queries(root / 'mutations' / name, obligations)
    failed = [item['name'] for item in obligations
              if item['expected'] == 'unsat' and item.get('actual') == 'sat']
    replay = control.get('replay', {})
    cases = replay.get('cases', [])
    detects = spec.get('detects')
    if (not detects or control.get('detects') != detects
            or control.get('detected_by') != failed or not set(detects).issubset(failed)
            or control.get('ok') is not True or replay.get('ok') is not True
            or [case.get('obligation') for case in cases] != detects
            or any(case.get('counterexample') is not True for case in cases)):
        raise ValueError('Mutation lacks a replayed counterexample: ' + name)


def validate_bundle(root, entries):
    """Bind build-only proof receipts to exact runtime policy source bytes."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Proof evidence bundle must be a regular directory')
    manifest, _ = _read(root / 'manifest.json')
    if set(manifest) != {'version', 'machines'} or manifest['version'] != 2:
        raise ValueError('Unsupported proof-only manifest')
    machines = manifest['machines']
    if type(machines) is not dict or not machines:
        raise ValueError('Required shared machine evidence is absent')
    accepted, prefixes = {}, set()
    for name, spec in sorted(machines.items()):
        if type(spec) is not dict or set(spec) != {'path', 'runtime_source'}:
            raise ValueError('Invalid proof machine descriptor')
        prefix, source = (str(_path(spec[key])) for key in ('path', 'runtime_source'))
        if prefix in prefixes:
            raise ValueError('Duplicate proof machine evidence prefix')
        prefixes.add(prefix)
        if source not in entries:
            raise ValueError('Checked runtime source is absent: ' + name)
        directory = root / prefix
        for parent in (directory, directory / 'proof'):
            if parent.is_symlink() or not parent.is_dir():
                raise ValueError('Proof evidence must use regular directories')
        hashes = _hashes(directory / 'inputs')
        receipt, receipt_bytes = _read(directory / 'proof/receipt.json')
        report, report_bytes = _read(directory / 'proof/report.json')
        inventory, _ = _read(directory / 'inputs/inventory.json')
        requirements, normalized = _read(directory / 'proof/requirements.json')
        if set(inventory) != {'version', 'properties', 'witnesses', 'mutations'} or inventory['version'] != 1:
            raise ValueError('Invalid proof requirement inventory')
        for kind in ('properties', 'witnesses', 'mutations'):
            required = _names(inventory[kind], kind)
            declared = [item['name'] for item in requirements.get(kind, [])]
            if set(required) != set(declared) or len(declared) != len(set(declared)):
                raise ValueError('Specification and required ' + kind + ' inventories differ')
            key = 'required_' + kind
            if receipt.get(key) != required or report.get(key) != required:
                raise ValueError('Proof requirement binding differs: ' + kind)
        verifier = receipt.get('verifier_sha256')
        if type(verifier) is not dict or not verifier:
            raise ValueError('Missing verifier input identities')
        expected = {'source.py', 'proof.py', 'inventory.json', 'solver/z3.whl'}
        expected.update('verifier/' + str(_path(key)) for key in verifier)
        if (set(hashes) != expected
                or any(hashes['verifier/' + key] != value for key, value in verifier.items())):
            raise ValueError('Verifier closure inventory or bytes differ')
        closure = _digest(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode())
        if receipt.get('input_sha256') != hashes or receipt.get('closure_sha256') != closure:
            raise ValueError('Proof input closure differs')
        if (receipt.get('version') != 3 or report.get('version') != 2
                or report.get('mode') != 'full' or report.get('ok') is not True):
            raise ValueError('Unsuccessful or unsupported proof-only evidence')
        if receipt.get('report_sha256') != _digest(report_bytes):
            raise ValueError('Proof report bytes differ')
        if (receipt.get('source_sha256') != hashes['source.py']
                or _digest(entries[source]) != hashes['source.py']):
            raise ValueError('Shipped policy differs from proved source')
        if (receipt.get('specification_sha256') != hashes['proof.py']
                or receipt.get('normalized_sha256') != _digest(normalized)):
            raise ValueError('Proof specification bytes differ')
        obligations = report.get('obligations')
        if type(obligations) is not list or not obligations:
            raise ValueError('Missing proof obligations')
        _queries(directory / 'proof', obligations)
        checks = {}
        for check in obligations:
            if check.get('name') in checks or check.get('ok') is not True:
                raise ValueError('Duplicate or failed proof obligation')
            if check.get('expected') not in ('sat', 'unsat') or check.get('actual') != check['expected']:
                raise ValueError('Unproved obligation')
            checks[check['name']] = check
        for kind, label, expected_result in (
                ('properties', 'property.', 'unsat'), ('witnesses', 'witness.', 'sat')):
            for required in inventory[kind]:
                if checks.get(label + required, {}).get('actual') != expected_result:
                    raise ValueError('Required claim was not checked: ' + required)
        mutations = report.get('mutations')
        if type(mutations) is not list or {item.get('name') for item in mutations} != set(inventory['mutations']):
            raise ValueError('Mutation evidence inventory differs')
        if len(mutations) != len(inventory['mutations']):
            raise ValueError('Duplicate mutation evidence')
        specs = {item['name']: item for item in requirements.get('mutations', [])}
        base = [(check['name'], check['expected']) for check in obligations]
        for item in mutations:
            _mutation(directory / 'proof', item, specs[item['name']], base)
        accepted[name] = {
            'receipt_sha256': _digest(receipt_bytes),
            'report_sha256': _digest(report_bytes),
            'closure_sha256': closure,
            'source_sha256': hashes['source.py'],
            'runtime_source': source,
        }
    return accepted
