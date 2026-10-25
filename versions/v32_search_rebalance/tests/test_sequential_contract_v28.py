"""Pure archive/driver contract tests; no API, estimator fits or real data."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module
builder=load('v28_builder',ROOT/'scripts/build_submission.py')
verifier=load('v28_verifier',ROOT/'scripts/verify_v28_sequential.py')


class SequentialContractTests(unittest.TestCase):
    def fake_project(self,root):
        (root/'src').mkdir();(root/'official').mkdir()
        for name in builder.SOURCE_FILES:(root/'src'/name).write_text('VALUE = 1\n')
        requirements=(ROOT/'official/requirements.txt').read_bytes()
        (root/'official/requirements.txt').write_bytes(requirements)
        (root/'requirements.txt').write_bytes(requirements)
        return root

    def archive(self,root,files):
        path=root/'input.zip'
        with zipfile.ZipFile(path,'w') as z:
            for name,blob in files.items():z.writestr(name,blob)
        return path,verifier.sha(path)

    def minimum(self):return {name:b'VALUE=1\n' for name in verifier.REQUIRED}

    def test_default_builder_excludes_old_architecture_and_reference_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.fake_project(Path(directory))
            for name in builder.EXCLUDED_SOURCE_FILES:(root/'src'/name).write_text('raise AssertionError("excluded")\n')
            for folder in ('reference_v22','tests'):
                (root/folder).mkdir();(root/folder/'solution.py').write_text('raise AssertionError("not release")\n')
            result=builder.build_submission(root)
            files,checks=verifier.read_archive(Path(result['path']),result['sha256'])
            self.assertTrue(checks['passed'])
            self.assertTrue(all(name.endswith('.py') for name in files))
            self.assertFalse({name+'.py' for name in verifier.BANNED}&files.keys())
            self.assertIn('frankenml_sequential.py',files)
            self.assertIn('frankenml_sequential_validation.py',files)

    def test_non_python_builder_request_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.fake_project(Path(directory))
            with self.assertRaisesRegex(builder.BuildError,'Python files only'):
                builder.build_submission(root,python_only=False)

    def test_dependency_contract_still_checked_without_shipping_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.fake_project(Path(directory));(root/'requirements.txt').write_text('new-unapproved-package\n')
            with self.assertRaisesRegex(builder.BuildError,'differs'):
                builder.build_submission(root)

    def test_builder_rejects_live_import_of_excluded_module(self):
        with tempfile.TemporaryDirectory() as directory:
            root=self.fake_project(Path(directory))
            (root/'src/frankenml_engine.py').write_text('from frankenml_async import AsyncSearch\n')
            with self.assertRaisesRegex(builder.BuildError,'missing local module'):
                builder.build_submission(root)

    def test_exact_sha_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path,_=self.archive(Path(directory),self.minimum())
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                verifier.read_archive(path,'0'*64)

    def test_non_python_and_path_members_rejected(self):
        for bad in ('requirements.txt','nested/extra.py','..\\extra.py'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError,'Only flat Python'):
                    verifier.check_sources({**self.minimum(),bad:b''})

    def test_missing_latest_tool_module_rejected(self):
        for name in ('frankenml_oof.py','frankenml_cleaning.py','frankenml_text.py','frankenml_qwen_vocab.py'):
            files=self.minimum();files.pop(name)
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'Missing'):
                verifier.check_sources(files)

    def test_old_architecture_member_rejected_even_unimported(self):
        for module in verifier.BANNED:
            with self.subTest(module=module),self.assertRaisesRegex(ValueError,'Excluded'):
                verifier.check_sources({**self.minimum(),module+'.py':b''})

    def test_static_and_literal_dynamic_imports_rejected(self):
        for source in ('import frankenml_async','from frankenml_harness import X',
                       'importlib.import_module("frankenml_async")','__import__("frankenml_harness")'):
            files=self.minimum();files['frankenml_engine.py']=source.encode()
            with self.subTest(source=source),self.assertRaisesRegex(ValueError,'forbidden'):
                verifier.check_sources(files)

    def test_archive_duplicate_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'input.zip'
            for mode in ('duplicate','symlink'):
                with zipfile.ZipFile(path,'w') as z:
                    for name,blob in self.minimum().items():z.writestr(name,blob)
                    if mode=='duplicate':
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore');z.writestr('solution.py','')
                    else:
                        info=zipfile.ZipInfo('evil.py');info.external_attr=0o120777<<16
                        z.writestr(info,'/elsewhere')
                with self.subTest(mode=mode),self.assertRaises(ValueError):
                    verifier.read_archive(path,verifier.sha(path))

    def test_missing_local_import_rejected(self):
        files=self.minimum();files['solution.py']=b'import frankenml_not_packaged\n'
        with self.assertRaisesRegex(ValueError,'missing flat local'):
            verifier.check_sources(files)

    def test_embedded_programs_compile_without_execution(self):
        for source in (verifier.IMPORTS,verifier.SMOKE):compile(source,'synthetic-verifier','exec')

    def test_runtime_guard_blocks_computed_import(self):
        # Execute only the import guard, before all resource/network/model code.
        prefix=verifier.PREFIX.split('from frankenml_sandbox import')[0]
        source=prefix+'\nimport importlib\nimportlib.import_module("frankenml_"+"async")\n'
        result=subprocess.run([sys.executable,'-c',source,'/tmp'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Banned execution module requested',result.stderr)

    def test_structural_run_preserves_exclusive_output_and_declares_no_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,digest=self.archive(root,self.minimum());output=root/'report'
            args=SimpleNamespace(archive=path,sha256=digest,output=output,smoke=False,cpu=None,timeout=1)
            self.assertEqual(verifier.verify(args),0)
            report=json.loads((output/'verification.json').read_text())
            self.assertFalse(report['smoke_requested']);self.assertEqual(report['attempts'],[])
            self.assertEqual(report['api_calls'],0)
            with self.assertRaises(FileExistsError):verifier.verify(args)


if __name__=='__main__':unittest.main()
