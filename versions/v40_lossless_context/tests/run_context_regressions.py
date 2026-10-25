"""Run historical context-only contracts with a pinned local source directory."""
import argparse
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import socket
import sys
import unittest
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--report',required=True);args=p.parse_args()
src=str(Path(args.source).resolve())
class SourceOnly(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.startswith('frankenml_'):
   return importlib.machinery.PathFinder.find_spec(fullname,[src])
sys.meta_path.insert(0,SourceOnly())
def denied(*a,**kw):raise RuntimeError('network disabled for context regression tests')
socket.create_connection=denied
suite=unittest.TestSuite()
for name in ['test_v25_context_erratum','test_context_tokens_v25','test_context_v18','test_context_evidence_v15','test_latest_failure_context_v18_rev3','test_evidence_memory_v19','test_decision_context_v20','test_aux_context_v18_rev2']:
 spec=importlib.util.spec_from_file_location(name,Path('tests')/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(m))
result=unittest.TextTestRunner(verbosity=2).run(suite)
report={'source_directory':src,'status':'PASS' if result.wasSuccessful() else 'FAIL','test_count':result.testsRun,
 'failures':[{'test':str(test),'last_line':error.splitlines()[-1]} for test,error in result.failures],
 'errors':[{'test':str(test),'last_line':error.splitlines()[-1]} for test,error in result.errors],
 'source_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(src).glob('*.py')},'api_calls':0,'model_fits':0}
Path(args.report).write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
