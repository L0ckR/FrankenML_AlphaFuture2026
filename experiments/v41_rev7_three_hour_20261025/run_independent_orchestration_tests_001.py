from pathlib import Path
import contextlib,importlib,json,os,signal,socket,subprocess,sys,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
def flatten(suite):
 for item in suite:
  if isinstance(item,unittest.TestSuite):yield from flatten(item)
  else:yield item
selected=[]
selected += list(flatten(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module('test_v41_rev7_comparison'))))
safety_names={'test_semantic_failure_is_fatal_with_only_allowlisted_metadata','test_malformed_or_unbound_marker_fails_closed_without_echoing_fields','test_semantic_scanner_binds_completed_request_across_incremental_polls','test_semantic_scanner_missing_or_wrong_prior_response_is_provenance_failure','test_semantic_reason_set_matches_exact_rev13_producer','test_low_quality_and_guard_rejection_never_stop'}
selected += [t for t in flatten(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module('test_v41_rev7_monitor_safety_v2'))) if t._testMethodName in safety_names]
selected += [t for t in flatten(unittest.defaultTestLoader.loadTestsFromModule(importlib.import_module('test_watch_v41_rev7_trace'))) if t._testMethodName in {'test_semantic_failure_export_is_counted_without_raw_error','test_chain_binding_matches_immutable_report_and_plan_sources'}]
with contextlib.ExitStack() as stack:
 for module,name in [(socket,'socket'),(socket,'create_connection'),(subprocess,'Popen'),(os,'kill'),(signal,'pidfd_send_signal')]:
  stack.enter_context(patch.object(module,name,side_effect=(OSError('No subprocess in independent metadata review') if name=='Popen' else AssertionError('Forbidden in independent metadata review: '+name))))
 result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selected))
print(json.dumps({'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'api_calls':0,'fits':0,'subprocess_dispatches':0,'signals':0,'scope':'Targeted independent offline runner, early observer, new semantic marker and safe trace checks; excluded all actual dummy-process tests.'}))
sys.exit(not result.wasSuccessful())
