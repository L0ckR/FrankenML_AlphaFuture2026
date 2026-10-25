"""Run current architectural regressions and retained ML contracts without live API."""
import os,sys,unittest,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
MODULES=['test_tabm_search_v30_rev1','test_ensemble_admission_v30','test_ensemble_components_v30',
 'test_request_policy_v30','test_provider_budget_integration_v30',
 'test_search_features','test_llm_recovery_and_recipes','test_controller_v29',
 'test_tabm_v29','test_tabm_integration_v29','test_secondary_budget_v29','test_llm_vocabulary_v9',
 'test_admission_integration_v29','test_decisions_v29','test_refit_completion_v29',
 'test_incremental_ensemble_v26','test_ensemble_tools_v27','test_ensemble_engine_v27','test_oof_v27','test_stacking_v27',
 'test_refit_quality_guard_v18','test_thread_control_v21','test_refit_v9',
 'test_fitted_transforms','test_text_v12','test_cleaning_v21','test_context_tokens_v25',
 'test_search_expansion_v18','test_sequential_search_v28','test_confirmation_metric_v26']
start=time.monotonic()
result=unittest.TextTestRunner(verbosity=2).run(unittest.TestLoader().loadTestsFromNames(MODULES))
import frankenml_engine
assert Path(frankenml_engine.__file__).resolve()==ROOT/'src/frankenml_engine.py'
report={'tests_run':result.testsRun,'passed':result.wasSuccessful(),'elapsed_seconds':time.monotonic()-start,
 'failures':[str(t) for t,_ in result.failures],'errors':[str(t) for t,_ in result.errors],
 'skipped':[(str(t),why) for t,why in result.skipped],'modules':MODULES,
 'scope':'unit and local model contracts; no live provider; not ML quality comparison'}
(ROOT/'validation/contract_tests.json').write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
