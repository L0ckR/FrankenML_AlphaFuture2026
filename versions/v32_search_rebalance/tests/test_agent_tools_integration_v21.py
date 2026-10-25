"""Cross-module contracts; tiny synthetic records, no provider or dataset access."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_config import Config
from frankenml_context import resolve_recipe_override
from frankenml_llm import Planner, compact_experiment, measured_parent_comparisons, sanitize_candidate
from frankenml_research import make_observed_facts
from frankenml_search import ExperimentGraph, sanitize


def trial(candidate, name='p0', utility=.6):
    return {'trial_id': name, 'status': 'ok', 'score': utility, 'utility': utility,
            'elapsed_seconds': 1., 'split_hash': 'primary', 'purpose': 'primary_search',
            'task_type': 'classification', 'diagnostics': {'metric': 'macro_f1'},
            'candidate': copy.deepcopy(candidate)}


class AgentToolsIntegrationTests(unittest.TestCase):
    def test_cleaner_survives_llm_parent_transport_and_can_be_ablated(self):
        base = {'family': 'linear_svm', 'params': {'C': 1.}, 'features': {}}
        clean = sanitize(sanitize_candidate({**base, 'cleaning': {
            'method': 'iqr', 'columns': ['b', 'a']}}))
        parent = trial(clean)
        child = sanitize(sanitize_candidate(resolve_recipe_override({
            'parent_id': 'p0', 'overrides': {'params': {'C': 2.}}}, [parent])))
        self.assertEqual(child['cleaning'], clean['cleaning'])
        changed = sanitize(sanitize_candidate(resolve_recipe_override({
            'parent_id': 'p0', 'overrides': {'cleaning': {
                'action': 'drop', 'downweight_factor': {'$delete': True}}}}, [parent])))
        self.assertEqual(changed['cleaning']['action'], 'drop')
        self.assertNotIn('downweight_factor', changed['cleaning'])
        ablated = sanitize(sanitize_candidate(resolve_recipe_override({
            'parent_id': 'p0', 'overrides': {'cleaning': None}}, [parent])))
        kw = {'task_type': 'classification', 'metric': 'macro_f1'}
        self.assertEqual(semantic_fingerprint(ablated, **kw), semantic_fingerprint(base, **kw))
        self.assertNotEqual(semantic_fingerprint(clean, **kw), semantic_fingerprint(base, **kw))

    def test_none_cleaning_preserves_legacy_identity_and_unsupported_routes_fail(self):
        base = {'family': 'lightgbm', 'params': {}, 'features': {}}
        expected = semantic_fingerprint(base, task_type='classification')
        for disabled in (None, {}, {'method': 'none'}):
            got = sanitize(sanitize_candidate({**base, 'cleaning': disabled}))
            self.assertEqual(semantic_fingerprint(got, task_type='classification'), expected)
        for family in ('kmeans', 'isolation_forest', 'lightgbm_ranker'):
            self.assertIsNone(sanitize_candidate({'family': family, 'cleaning': {'method': 'mad'}}))

    def test_cleaning_diagnostics_are_bounded_visible_grounded_and_separate_from_score(self):
        base = {'family': 'linear', 'params': {'C': 1.}, 'features': {}}
        parent = trial(base)
        child = trial({**base, 'parent_id': 'p0', 'cleaning': {'method': 'iqr'}}, 'c1', .59)
        child['metadata'] = {'training_cleaning': {'status': 'applied', 'input_rows': 100,
            'kept_rows': 95, 'removed_rows': 5, 'affected_rows': 5, 'actual_detector_fits': 0,
            'verbose_internal_arrays': list(range(10000))}}
        before = copy.deepcopy(child)
        compact = compact_experiment(child)
        self.assertLess(len(json.dumps(compact)), 5000)
        facts = {f['fact_id']: f['value'] for f in make_observed_facts({'evidence': [compact]})}
        self.assertEqual(facts['c1:training_cleaning.removed_rows'], 5)
        self.assertEqual(facts['c1:score'], .59)
        self.assertEqual(child, before)
        delta = measured_parent_comparisons([parent, child])[0]
        self.assertEqual(delta['changed_components'], ['training_cleaning'])
        self.assertLess(delta['utility_delta'], 0.)

    def test_invalid_llm_family_and_parameters_do_not_drop_valid_sibling(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = Planner({'task_type': 'regression', 'metric': 'rmse'}, Path(directory),
                time.monotonic() + 30, enabled=False, loop='legacy')
            response = {'candidates': [
                {'family': 'gaussian_nb'},
                {'family': 'knn', 'params': {'weights': 'unsupported'}},
                {'family': 'linear_svm', 'params': {'C': 2.}},
            ]}
            with patch.object(planner, '_chat', return_value=response):
                candidates = planner.propose({}, [], [], 20.)
            self.assertEqual([c['family'] for c in candidates], ['linear_svm'])
            self.assertEqual(planner.candidate_rejections_by_reason['unsupported_task_family'], 1)
            self.assertEqual(planner.candidate_rejections_by_reason['invalid_execution_parameters'], 1)


class OptimizerIntegrationTests(unittest.TestCase):
    def graph(self, policy='optuna', loop='adaptive'):
        graph = ExperimentGraph('classification', 'macro_f1', policy, 28, llm_loop=loop)
        base = sanitize({'family': 'linear', 'params': {'C': 1.}, 'features': {}})
        graph.drafts = [base]
        graph.observe(trial(base))
        return graph

    def test_default_is_unchanged_and_optuna_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Config.from_env().policy, 'portfolio')
        with patch.dict(os.environ, {'FRANKEN_POLICY': 'optuna'}, clear=True):
            self.assertEqual(Config.from_env().policy, 'optuna')
        self.assertIsNone(self.graph('portfolio').parameter_tuner)

    def test_optuna_ask_uses_ordinary_selection_and_worker_observation(self):
        graph = self.graph()
        candidate = graph.next(.2, 100.)
        self.assertEqual(candidate['proposal_source'], 'optuna')
        self.assertEqual(candidate['origin'], 'builtin')
        self.assertEqual(graph.parameter_tuner.diagnostics()['pending'], 1)
        graph.observe(trial(candidate, 't1', .7))
        diagnostics = graph.parameter_tuner.diagnostics()
        self.assertEqual(diagnostics['pending'], 0)
        self.assertEqual(diagnostics['observed'], 1)
        self.assertEqual(diagnostics['model_fits_performed_by_tuner'], 0)
        self.assertTrue(graph.is_seen(candidate))

    def test_affordable_draft_and_fresh_llm_proposal_precede_new_ask(self):
        for loop in ('legacy', 'adaptive'):
            with self.subTest(loop=loop):
                graph = self.graph(loop=loop)
                for i in (1, 2):
                    graph.observe(trial(sanitize({'family': 'linear', 'params': {'C': 1. + i}}), f'p{i}'))
                draft = sanitize({'family': 'knn', 'params': {'n_neighbors': 9}})
                graph.drafts.append(draft)
                self.assertEqual(graph.next(.2, 100.)['family'], 'knn')
                external = {'family': 'linear_svm', 'params': {'C': 5.}, 'origin': 'llm'}
                self.assertEqual(graph.enqueue([external]), 1)
                self.assertEqual(graph.next(.2, 100.)['origin'], 'llm')
                self.assertEqual(graph.parameter_tuner.diagnostics()['asked'], 0)

    def test_unexecuted_ask_can_be_closed_without_a_score(self):
        graph = self.graph()
        c = graph.next(.2, 100.)
        receipt = graph.discard(c, split_hash='primary', reason='search_budget_exhausted_before_fit')
        self.assertEqual(receipt['optimizer_state'], 'fail')
        self.assertFalse(receipt['model_fit_performed'])
        self.assertEqual(graph.parameter_tuner.diagnostics()['pending'], 0)
        self.assertEqual(len(graph.records), 1)

    def test_missing_backend_falls_back_to_finite_builtin_search(self):
        graph = self.graph()
        with patch('frankenml_tuning.importlib.import_module', side_effect=ModuleNotFoundError('missing')):
            c = graph.next(.2, 100.)
        self.assertIsNotNone(c)
        self.assertNotEqual(c.get('proposal_source'), 'optuna')
        self.assertEqual(graph.parameter_tuner.diagnostics()['asked'], 0)

    def test_mutations_of_tuned_parent_do_not_forge_new_optimizer_provenance(self):
        graph = self.graph()
        c = graph.next(.2, 100.)
        parent = trial(c, 't1', .7)
        graph.observe(parent)
        mutations = graph._mutations(parent, graph.ranked())
        self.assertTrue(mutations)
        for candidate in mutations:
            self.assertEqual(candidate['parent_id'], 't1')
            for key in ('parameter_tuning', 'proposal_source', 'optimizer'):
                self.assertNotIn(key, candidate)

    def test_real_worker_results_feed_tuner_and_survive_final_refit(self):
        from frankenml_engine import Engine
        from test_confirmation_engine_v20 import synthetic_task
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            task = synthetic_task(root)
            config = Config(seconds=60, threads=1, memory_mb=4096, policy='optuna',
                max_trials=3, trial_seconds=10, max_models=1, ensemble=False, llm=False, refit=True)
            with patch('frankenml_engine.Config.from_env', return_value=config), \
                    patch('frankenml_engine.load_task', return_value=task):
                engine = Engine(task.task_path, time.monotonic())
            # A one-family fixture reaches ask/tell in three tiny worker fits;
            # this does not change the production portfolio or any benchmark.
            engine.graph.drafts = [sanitize({'family': 'linear', 'params': {'alpha': 1.}})]
            engine.run()
            report = json.loads((root / 'frankenml_report.json').read_text())
            self.assertEqual(report['trials_successful'], 3)
            self.assertEqual(report['parameter_tuning']['observed'], 2)
            self.assertEqual(report['parameter_tuning']['pending'], 0)
            self.assertEqual(report['parameter_tuning']['model_fits_performed_by_tuner'], 0)
            self.assertTrue(task.output_path.is_file())
            refits = json.loads((engine.directory / 'refits.json').read_text())
            self.assertTrue(any(r['status'] == 'ok' and r['refit_completion']['complete'] for r in refits))


if __name__ == '__main__':
    unittest.main()
