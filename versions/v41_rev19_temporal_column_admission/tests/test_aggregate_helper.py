"""Pure aggregate gating tests; no output reports or model execution."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

BASE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('_aggregate',BASE/'scripts/aggregate_bounded_validation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Aggregate(unittest.TestCase):
    def test_missing_required_stage_is_not_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):m.require_stage(Path(temp)/'absent.json','PASS')
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_failed_and_relabelled_stage_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'record.json';p.write_text(json.dumps({'status':'FAIL'}))
            with self.assertRaises(AssertionError):m.require_stage(p,'PASS')
            p.write_text(json.dumps({'status':'PASS','component_plan':{'sha256':'other'}}))
            with self.assertRaises(AssertionError):m.require_stage(p,'PASS',component_plan={'sha256':'expected'})

    def test_registered_identities_only_and_deduplicate_key(self):
        identity={'pid':12,'start_ticks':'34','boot_id':'boot','namespace':'pid:[1]'}
        found=m.identities_in({'actor':identity,'workers':[dict(identity)],'unrelated':{'pid':99}})
        self.assertEqual(len(found),2)
        self.assertEqual(len({m.identity_key(x) for x in found}),1)

    def test_build_is_read_only_and_no_model_imports(self):
        tree=ast.parse((BASE/'scripts/aggregate_bounded_validation.py').read_text())
        build=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_summary')
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='write' for n in ast.walk(build)))
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):self.assertFalse(any(a.name.startswith(('frankenml','openai','numpy','pickle','subprocess','socket')) for a in n.names))

if __name__=='__main__':unittest.main()
