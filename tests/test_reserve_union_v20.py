"""Resource reservation must cover every permitted final-selection pool; no fits."""
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from frankenml_config import Config
from frankenml_engine import Engine


def fixture(ensemble=True):
    engine = Engine.__new__(Engine)
    engine.config = Config(seconds=10620, ensemble=ensemble, max_models=3, refit=True)
    engine.task = SimpleNamespace(X=list(range(100)), task_type='regression', metric='rmse', task_metadata={})
    engine.train_idx = list(range(80)); engine._supervised_guard_enabled = True
    rows = [{'trial_id': f'base{i}', 'origin': 'builtin', 'utility': 10-i/10,
        'candidate': {'family': 'lightgbm', 'params': {'num_leaves': 31+i}},
        'elapsed_seconds': 1., 'actual_training_rows': 80} for i in range(8)]
    rows += [{'trial_id': 'pure_cat', 'origin': 'builtin', 'utility': 1.,
        'candidate': {'family': 'catboost', 'params': {}}, 'elapsed_seconds': 500., 'actual_training_rows': 80},
        {'trial_id': 'llm_cat', 'origin': 'llm', 'utility': 20.,
        'candidate': {'family': 'catboost', 'params': {}, 'origin': 'llm', 'parent_id': 'base0'},
        'elapsed_seconds': 1., 'actual_training_rows': 80}]
    engine.records = rows; engine.research_results = []; engine.successes = [(r,None,None) for r in rows]
    engine.best_state = {'members': [{'trial_id': 'llm_cat', 'weight': 1., 'trial_seconds': 1.}]}
    return engine


class ReserveUnionTests(unittest.TestCase):
    def test_pure_family_outside_top_eight_is_not_masked_by_llm_family_winner(self):
        engine = fixture()
        reserved = engine.reserve()
        self.assertIn('pure_cat', engine._refit_reservation_pool)
        self.assertGreaterEqual(reserved, engine._refit_cost_estimates['pure_cat'] + 15.)

    def test_nonensemble_reserves_pure_best_single_when_llm_incumbent_is_cheaper(self):
        engine = fixture(ensemble=False)
        engine.records[0]['elapsed_seconds'] = 500.
        reserved = engine.reserve()
        self.assertIn('base0', engine._refit_reservation_pool)
        self.assertGreaterEqual(reserved, engine._refit_cost_estimates['base0'] + 15.)

    def test_confirmed_family_winner_is_not_masked_by_unconfirmed_descendant(self):
        engine = fixture()
        for name, utility, elapsed in [('confirmed_tree', .5, 700.), ('unconfirmed_tree', 30., 1.)]:
            row = {'trial_id': name, 'origin': 'llm', 'utility': utility,
                'candidate': {'family': 'extra_trees', 'params': {}, 'origin': 'llm', 'parent_id': 'base0', 'id': name},
                'elapsed_seconds': elapsed, 'actual_training_rows': 80}
            engine.records.append(row); engine.successes.append((row,None,None))
        engine.research_results = [{'synthetic_verified_receipt': True}]
        # This unit checks reservation consumers; the exact proof producer has
        # its own typed provenance/completeness tests in test_decisions_v20.
        with patch('frankenml_engine.build_decision_state', return_value={}), \
             patch('frankenml_engine.candidate_decision', side_effect=lambda c,s: {
                 'eligible_for_final_comparison': c.get('id') == 'confirmed_tree'}):
            reserved = engine.reserve()
        self.assertIn('confirmed_tree', engine._refit_reservation_pool)
        self.assertGreaterEqual(reserved, engine._refit_cost_estimates['confirmed_tree'] + 15.)


if __name__ == '__main__': unittest.main()
