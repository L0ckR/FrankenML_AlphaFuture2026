#!/usr/bin/env python3
"""Run the selected V28 regression and new contract checks, no live API."""
import os, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests'),str(ROOT/'scripts')]
MODULES=['test_ensemble_engine_v27', 'test_ensemble_tools_v27', 'test_oof_v27', 'test_stacking_v27', 'test_incremental_ensemble_v26', 'test_engine_selection_v26', 'test_codegen_selection_engine_v22', 'test_llm_selection_v22', 'test_decisions_v20', 'test_cv_v21', 'test_refit_budget_v17', 'test_refit_quality_guard_v18', 'test_screening_runtime_v25', 'test_screening_efficiency_v26', 'test_context_tokens_v25', 'test_thread_control_v21', 'test_research_feedback_wall_v18', 'test_rejection_feedback_v19', 'test_search_expansion_v18', 'test_ensemble_worker_v27', 'test_aux_context_v18_rev2', 'test_llm_time_budget_v24', 'test_llm_budget_v18', 'test_research_tools_v16', 'test_effective_candidates_v15', 'test_sequential_contract_v28', 'test_sequential_loop_v28', 'test_sequential_planner_v28', 'test_sequential_reserve_integration_v28', 'test_sequential_search_v28', 'test_sequential_validation_v28']
if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestLoader().loadTestsFromNames(MODULES))
    raise SystemExit(not result.wasSuccessful())
