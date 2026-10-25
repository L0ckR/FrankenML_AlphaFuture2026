"""Synthetic filesystem seals only: no package import, install, fit or data."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1]/'scripts/seal_v21_runtime.py'
SPEC = importlib.util.spec_from_file_location('seal_runtime_v21', MODULE)
seal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seal)


def distribution(root, name, *, version='1.0', extra_records=()):
    source = root/name/'__init__.py'
    source.parent.mkdir(parents=True)
    source.write_text('VALUE = 1\n')
    info = root/f'{name}-{version}.dist-info'
    info.mkdir()
    (info/'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n')
    with (info/'RECORD').open('w', newline='') as stream:
        writer=csv.writer(stream)
        for relative in (str(source.relative_to(root)),str((info/'METADATA').relative_to(root)),
                         str((info/'RECORD').relative_to(root)),*extra_records):
            writer.writerow([relative,'',''])
    return source,info


def fixture(base):
    venv=base/'venv';site=venv/'lib/python3.12/site-packages';site.mkdir(parents=True)
    (venv/'bin').mkdir();(venv/'bin/python').write_bytes(b'synthetic-interpreter')
    (venv/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
    distribution(site,'base_pkg')
    deps=base/'deps';deps.mkdir();distribution(deps,'optional_pkg')
    archive=base/'source.zip';archive.write_bytes(b'synthetic-source-archive')
    return venv,site,deps,archive,base/'runtime.json'


class RuntimeSealTests(unittest.TestCase):
    def test_create_verify_includes_actual_unrecorded_bytes_without_importing(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,deps,archive,out=fixture(Path(tmp))
            extra=deps/'unrecorded_native.so';extra.write_bytes(b'native-bytes')
            (deps/'optional_pkg/__init__.py').write_text("raise RuntimeError('must never import packages')\n")
            result=seal.create_seal(venv,deps,archive,out)
            self.assertEqual(result['status'],'sealed')
            self.assertEqual(seal.verify_seal(out)['status'],'verified')
            saved=json.loads(out.read_text())
            self.assertEqual([x['name'] for x in saved['distributions']],['optional_pkg','base_pkg'])
            self.assertIn(str(extra),{x['path'] for x in saved['files']})
            self.assertEqual(saved['source_archive']['sha256'],seal._digest(archive)['sha256'])
            self.assertFalse(saved['scope']['task_data_read'])
            with self.assertRaises(FileExistsError):seal.create_seal(venv,deps,archive,out)

    def test_same_size_source_change_detected_with_unchanged_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,deps,archive,out=fixture(Path(tmp));seal.create_seal(venv,deps,archive,out)
            (deps/'optional_pkg/__init__.py').write_text('VALUE = 2\n')
            with self.assertRaisesRegex(ValueError,'seal mismatch'):seal.verify_seal(out)

    def test_added_unrecorded_source_and_removed_recorded_source_fail(self):
        for mutation in ('new','remove'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as tmp:
                venv,site,deps,archive,out=fixture(Path(tmp));seal.create_seal(venv,deps,archive,out)
                if mutation=='new':(deps/'extra.py').write_text('X=1\n')
                else:(deps/'optional_pkg/__init__.py').unlink()
                with self.assertRaises(ValueError):seal.verify_seal(out)

    def test_archive_interpreter_and_distribution_metadata_are_sealed(self):
        for which in ('archive','interpreter','metadata','record'):
            with self.subTest(which=which),tempfile.TemporaryDirectory() as tmp:
                venv,site,deps,archive,out=fixture(Path(tmp));seal.create_seal(venv,deps,archive,out)
                target={'archive':archive,'interpreter':venv/'bin/python',
                    'metadata':deps/'optional_pkg-1.0.dist-info/METADATA',
                    'record':deps/'optional_pkg-1.0.dist-info/RECORD'}[which]
                target.write_bytes(target.read_bytes()+b'\nchanged\n')
                with self.assertRaises(ValueError):seal.verify_seal(out)

    def test_optional_deps_absence_is_explicit_and_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,_,archive,out=fixture(Path(tmp));seal.create_seal(venv,None,archive,out)
            saved=json.loads(out.read_text());self.assertIsNone(saved['deps_path'])
            self.assertEqual(len(saved['distributions']),1)
            self.assertEqual(seal.verify_seal(out)['status'],'verified')

    def test_cache_exclusion_explicit_and_new_pycache_does_not_change_source_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,deps,archive,out=fixture(Path(tmp));seal.create_seal(venv,deps,archive,out)
            cache=deps/'optional_pkg/__pycache__';cache.mkdir()
            (cache/'__init__.cpython-312.pyc').write_bytes(b'cache')
            (deps/'other.pyc').write_bytes(b'cache')
            self.assertEqual(seal.verify_seal(out)['status'],'verified')
            self.assertIn('PYTHONPYCACHEPREFIX',json.loads(out.read_text())['scope']['bytecode_cache'])

    def test_record_script_outside_site_but_inside_venv_is_included(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,deps,archive,out=fixture(Path(tmp))
            script=venv/'bin/tool';script.write_text('#!/python\n')
            record=site/'base_pkg-1.0.dist-info/RECORD'
            with record.open('a',newline='') as stream:csv.writer(stream).writerow(['../../../bin/tool','',''])
            seal.create_seal(venv,deps,archive,out)
            self.assertIn(str(script),{x['path'] for x in json.loads(out.read_text())['files']})
            script.write_text('changed')
            with self.assertRaises(ValueError):seal.verify_seal(out)

    def test_escaping_record_or_symlink_fail_without_reading_unrelated_files(self):
        for method in ('record','link','pth','pth_missing','editable'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp);venv,site,deps,archive,out=fixture(base)
                secret=base/'outside.txt';secret.write_text('not-runtime')
                if method=='record':
                    with (deps/'optional_pkg-1.0.dist-info/RECORD').open('a',newline='') as stream:
                        csv.writer(stream).writerow(['../outside.txt','',''])
                elif method=='link':(deps/'linked.py').symlink_to(secret)
                elif method in ('pth','pth_missing'):(deps/'external.pth').write_text(str(base if method=='pth' else base/'not_yet_created')+'\n')
                else:(deps/'optional_pkg-1.0.dist-info/direct_url.json').write_text(json.dumps({'dir_info':{'editable':True}}))
                with self.assertRaises(ValueError):seal.create_seal(venv,deps,archive,out)
                self.assertFalse(out.exists())

    def test_partial_or_legacy_install_fails_instead_of_claiming_complete_seal(self):
        for which in ('missingrecord','egg'):
            with self.subTest(which=which),tempfile.TemporaryDirectory() as tmp:
                venv,site,deps,archive,out=fixture(Path(tmp))
                if which=='missingrecord':(deps/'optional_pkg-1.0.dist-info/RECORD').unlink()
                else:(deps/'other.egg-link').write_text('/outside\n')
                with self.assertRaises(ValueError):seal.create_seal(venv,deps,archive,out)

    def test_seal_cannot_mutate_the_inventory_it_seals(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv,site,deps,archive,_=fixture(Path(tmp));out=deps/'runtime.json'
            with self.assertRaisesRegex(ValueError,'inside'):seal.create_seal(venv,deps,archive,out)
            self.assertFalse(out.exists())

    def test_file_mutation_during_hashing_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'x';file.write_bytes(b'abc')
            original=Path.stat;count=0
            def changing(path,*args,**kwargs):
                nonlocal count
                if path==file:
                    count+=1
                    if count==2:file.write_bytes(b'changed')
                return original(path,*args,**kwargs)
            with patch.object(Path,'stat',changing),self.assertRaisesRegex(ValueError,'changed while hashing'):
                seal._digest(file)


if __name__=='__main__':unittest.main()
