from pathlib import Path
import contextlib, importlib, json, os, signal, socket, subprocess, sys, unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
EXCLUDED={'test_controlled_dummy_process_exact_identity_is_retired','test_armed_monitor_retires_only_registered_dummy_on_new_schema_error','test_bound_chain_issue_retires_only_registered_dummy'}
def flatten(suite):
 for item in suite:
  if isinstance(item,unittest.TestSuite):yield from flatten(item)
  else:yield item
modules=['test_v41_rev7_comparison','test_v41_rev7_monitor_safety_v2','test_watch_v41_rev7_trace']
suite=unittest.TestSuite(t for m in modules for t in flatten(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module(m))) if t._testMethodName not in EXCLUDED)
with contextlib.ExitStack() as stack:
 for module, name in [(socket,'socket'),(socket,'create_connection'),(subprocess,'Popen'),(os,'kill'),(signal,'pidfd_send_signal')]:
  stack.enter_context(patch.object(module,name,side_effect=(OSError('Metadata-only subprocess unavailable') if name=='Popen' else AssertionError('Metadata-only execution forbids '+name))))
 result=unittest.TextTestRunner(verbosity=2).run(suite)
print(json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'excluded_dummy_tests':sorted(EXCLUDED),'model_fits':0,'api_calls':0,'signals':0,'launches':0}))
sys.exit(not result.wasSuccessful())
