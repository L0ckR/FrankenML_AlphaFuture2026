#!/usr/bin/env python3
"""Seal local Python dependency content and the submitted source archive.

No packages are imported/installed and no task data or credentials are read.
The seal covers all non-cache files in the supplied site-package roots, not
merely declared versions. It is a content/reproducibility manifest, not a
sandbox, dependency vulnerability assessment or operating-system attestation.
"""
from __future__ import annotations

import argparse
import csv
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

SCHEMA_VERSION = 1
CACHE_POLICY = ('__pycache__ directories and .pyc/.pyo files are excluded; run with a fresh '
                'PYTHONPYCACHEPREFIX to avoid reading existing unsealed bytecode caches')


def _digest(path):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('File changed while hashing: ' + str(path))
    return {'sha256': digest.hexdigest(), 'size': before.st_size}


def _cache(path):
    return '__pycache__' in Path(path).parts or Path(path).suffix in {'.pyc', '.pyo'}


def _inside(path, roots):
    return any(path.is_relative_to(root) for root in roots)


def _scan(root):
    """Inventory before hashing, rejecting escaping directory/file symlinks."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Package root is not a directory')
    files = {}
    def walk(directory, ancestors):
        real = directory.resolve(strict=True)
        if real in ancestors:
            raise ValueError('Cyclic package directory symlink')
        if not real.is_relative_to(root):
            raise ValueError('Package directory symlink escapes the sealed root: ' + str(directory))
        for entry in sorted(directory.iterdir(), key=lambda p:p.name):
            if _cache(entry.relative_to(root)):
                continue
            resolved = entry.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ValueError('Package file symlink escapes the sealed root: ' + str(entry))
            if entry.is_dir():
                walk(entry, ancestors | {real})
            elif entry.is_file():
                files[str(entry.absolute())] = {'link_target': os.readlink(entry) if entry.is_symlink() else None}
            else:
                raise ValueError('Unsupported non-regular dependency entry: ' + str(entry))
    walk(root, set())
    return files


def _sites(base_venv, deps_path):
    base = Path(base_venv).resolve(strict=True)
    sites = sorted({p.resolve() for pattern in ('lib/python*/site-packages', 'Lib/site-packages')
                    for p in base.glob(pattern) if p.is_dir()}, key=str)
    if not sites:
        raise ValueError('No installed site-packages found in base virtual environment')
    roots = ([Path(deps_path).resolve(strict=True)] if deps_path is not None else []) + sites
    if len(set(roots)) != len(roots) or any(not p.is_dir() for p in roots):
        raise ValueError('Distinct existing package roots are required')
    for i, left in enumerate(roots):
        if any(left.is_relative_to(right) or right.is_relative_to(left) for right in roots[i+1:]):
            raise ValueError('Package roots must not overlap')
    return base, roots


def _distribution_inventory(roots, base):
    distributions, extra_paths = [], set()
    allowed = [base, *roots]
    for root in roots:
        for info in sorted(root.glob('*.dist-info')):
            metadata, record = info/'METADATA', info/'RECORD'
            if not metadata.is_file() or not record.is_file():
                raise ValueError('Installed distribution lacks METADATA/RECORD: ' + str(info))
            fields = BytesParser().parsebytes(metadata.read_bytes(), headersonly=True)
            name, version = fields.get('Name'), fields.get('Version')
            if not name or not version:
                raise ValueError('Distribution name/version missing: ' + str(info))
            direct = info/'direct_url.json'
            if direct.is_file():
                direct_data = json.loads(direct.read_text(encoding='utf-8'))
                if direct_data.get('dir_info', {}).get('editable') is True:
                    raise ValueError('Editable installs require a separate source seal; refusing: ' + str(info))
            count = cache_count = 0
            with record.open(newline='', encoding='utf-8') as stream:
                for row in csv.reader(stream):
                    if len(row) != 3 or not row[0]:
                        raise ValueError('Malformed installed RECORD: ' + str(record))
                    count += 1
                    relative = Path(row[0])
                    if _cache(relative):
                        cache_count += 1
                        continue
                    if relative.is_absolute():
                        raise ValueError('Absolute installed RECORD path is unsupported')
                    entry = root/relative
                    if not entry.is_file():
                        raise ValueError('Missing installed RECORD file: ' + str(entry))
                    resolved = entry.resolve(strict=True)
                    if not _inside(resolved, allowed):
                        raise ValueError('Installed RECORD source escapes supplied runtime: ' + str(entry))
                    extra_paths.add(os.path.abspath(entry))
            distributions.append({'name': name, 'version': version, 'root': str(root),
                'metadata_path': str(metadata), 'metadata_sha256': _digest(metadata)['sha256'],
                'record_path': str(record), 'record_sha256': _digest(record)['sha256'],
                'direct_url_sha256': _digest(direct)['sha256'] if direct.is_file() else None,
                'record_entries': count, 'ignored_bytecode_entries': cache_count})
        for legacy in list(root.glob('*.egg-link')) + list(root.glob('*.egg-info')):
            raise ValueError('Legacy/editable install lacks a complete RECORD source contract: ' + str(legacy))
        # Path injection from a .pth file can expose source outside supplied
        # roots. Executable .pth hooks are sealed but never executed here.
        for pth in root.glob('*.pth'):
            for line in pth.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if not line or line.startswith('#') or line.startswith(('import ', 'import\t')):
                    continue
                injected = (root/line).resolve()
                if not _inside(injected, roots):
                    raise ValueError('External .pth source path requires an explicit runtime root: ' + str(pth))
    return distributions, extra_paths


def collect_runtime(base_venv, deps_path, archive):
    base, roots = _sites(base_venv, deps_path)
    initial = {str(root): _scan(root) for root in roots}
    distributions, extras = _distribution_inventory(roots, base)
    inventory = {}
    for entries in initial.values():
        inventory.update(entries)
    for path in extras:
        p = Path(path)
        inventory.setdefault(path, {'link_target': os.readlink(p) if p.is_symlink() else None})
    for name in ('pyvenv.cfg',):
        path = base/name
        if path.is_file():
            inventory[str(path)] = {'link_target': None}
    files = [{'path': path, **info, **_digest(path)} for path, info in sorted(inventory.items())]
    if initial != {str(root): _scan(root) for root in roots}:
        raise ValueError('Runtime file inventory changed while sealing')
    executable = next((p for p in (base/'bin/python', base/'Scripts/python.exe') if p.is_file()), None)
    if executable is None:
        raise ValueError('Virtual environment Python executable missing')
    archive_path = Path(archive).resolve(strict=True)
    if not archive_path.is_file():
        raise ValueError('Source archive must be a file')
    inventory_digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':'),
                                                ensure_ascii=False).encode()).hexdigest()
    return {'schema_version': SCHEMA_VERSION, 'base_venv': str(base),
        'deps_path': str(Path(deps_path).resolve()) if deps_path is not None else None,
        'package_roots_in_import_precedence_order': list(map(str, roots)),
        'source_archive': {'path': str(archive_path), **_digest(archive_path)},
        'python_executable': {'path': str(executable), 'resolved_path': str(executable.resolve()), **_digest(executable)},
        'distributions': distributions, 'files': files, 'file_count': len(files),
        'total_hashed_file_bytes': sum(row['size'] for row in files), 'inventory_sha256': inventory_digest,
        'scope': {'noncache_package_files': 'all files, including files absent from RECORD',
            'record_scripts': 'all existing noncache RECORD paths inside supplied virtual environment/roots',
            'versions_are_not_the_only_seal': True, 'bytecode_cache': CACHE_POLICY,
            'system_shared_libraries_and_stdlib': 'not sealed; Python executable itself is hashed',
            'pth_hooks': 'content sealed; not executed or proven free of dynamic imports',
            'network_or_imports_performed': False, 'task_data_read': False,
            'source_archive_required': True, 'paths_are_host_specific': True}}


def _write_exclusive(path, value):
    path = Path(path)
    if not path.parent.is_dir():
        raise ValueError('Output parent directory must already exist')
    handle, temporary = tempfile.mkstemp(prefix='.runtime-seal-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publication; existing seals cannot be overwritten.
    finally:
        Path(temporary).unlink(missing_ok=True)


def create_seal(base_venv, deps_path, archive, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Runtime seal already exists: ' + str(output))
    started = time.monotonic()
    content = collect_runtime(base_venv, deps_path, archive)
    if _inside(output, [Path(p) for p in content['package_roots_in_import_precedence_order']]):
        raise ValueError('Seal output cannot be inside a hashed package root')
    content['sealer'] = {'path': str(Path(__file__).resolve()), **_digest(__file__),
                         'running_python_version': sys.version, 'elapsed_seconds': time.monotonic()-started}
    _write_exclusive(output, content)
    return {'status': 'sealed', 'path': str(output), 'sha256': _digest(output)['sha256'],
            'file_count': content['file_count'], 'distribution_count': len(content['distributions']),
            'total_hashed_file_bytes': content['total_hashed_file_bytes'],
            'inventory_sha256': content['inventory_sha256']}


def verify_seal(path):
    path = Path(path).resolve(strict=True)
    expected = json.loads(path.read_text(encoding='utf-8'))
    if expected.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported runtime seal schema')
    if expected.get('sealer', {}).get('sha256') != _digest(__file__)['sha256']:
        raise ValueError('Runtime sealing implementation changed')
    actual = collect_runtime(expected['base_venv'], expected['deps_path'], expected['source_archive']['path'])
    wanted = {k:v for k,v in expected.items() if k != 'sealer'}
    if actual != wanted:
        changed = sorted(k for k in set(actual)|set(wanted) if actual.get(k) != wanted.get(k))
        raise ValueError('Runtime/source seal mismatch in: ' + ', '.join(changed))
    return {'status': 'verified', 'path': str(path), 'sha256': _digest(path)['sha256'],
            'file_count': actual['file_count'], 'inventory_sha256': actual['inventory_sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('create')
    create.add_argument('--base-venv', required=True, type=Path)
    create.add_argument('--deps-path', type=Path)
    create.add_argument('--archive', required=True, type=Path)
    create.add_argument('--output', required=True, type=Path)
    verify = sub.add_parser('verify')
    verify.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args()
    result = (create_seal(args.base_venv, args.deps_path, args.archive, args.output)
              if args.command == 'create' else verify_seal(args.manifest))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
