"""Synthetic X and execution-metadata contracts; no models, APIs or outer data."""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from frankenml_sequential_validation import assess_reserve_retention, adaptive_selection_guard
from frankenml_ensemble_tools import resolve_ensemble_candidate
from frankenml_validation import secondary_splits
from test_decisions_v20 import paired, sha


def history(code=False):
    rows=[]
    for identity,origin,alpha,score in [('base','builtin',1.,2.),('child','llm',2.,1.)]:
        candidate={'family':'linear','params':{'alpha':alpha},'features':{}}
        if origin=='llm':candidate['parent_id']='base'
        if code and origin=='llm':candidate['feature_code']='def transform(X):\n    return X.copy()\n'
        rows.append({'trial_id':identity,'candidate':candidate,'origin':origin,'status':'ok','score':score,
            'utility':-score,'split_hash':'primary','purpose':'primary_search',
            'worker_started':True,'training_completed':True})
    return rows


def temporal_plan(periods=4):
    X=pd.DataFrame({'period':np.repeat(np.arange(1,periods+1),20),'x':np.arange(periods*20)})
    y=np.arange(len(X),dtype=float)
    train=np.flatnonzero(X.period.to_numpy()<periods);valid=np.flatnonzero(X.period.to_numpy()==periods)
    info={'kind':'temporal_last_period','details':{'column':'period'}}
    plan=secondary_splits(X,y,'regression',train,valid,info,20261028,max_folds=2)
    return X,train,valid,info,plan


def pair_on_plan(rows,plan,*,candidate='child',baseline='base',identity='research_pair',gains=None,code=False):
    folds,metadata=plan;gains=gains or tuple(.4 for _ in folds)
    if code:
        virtual=copy.deepcopy(next(row for row in rows if row['trial_id']==candidate))
        virtual['trial_id']='without_code';virtual['candidate'].pop('feature_code')
        result=paired(rows+[virtual],candidate=candidate,baseline='without_code',identity=identity,gains=gains)
        result.update(tool='ablate_feature_code',baseline_record_id='without_code',baseline_recipe=virtual['candidate'])
        result['action']={'tool':'ablate_feature_code','trial_id':candidate}
    else:result=paired(rows,candidate=candidate,baseline=baseline,identity=identity,gains=gains)
    result['validation_plan']=copy.deepcopy(metadata)
    for side in ('candidate','baseline'):
        for row,fold in zip(result['evaluations'][side],folds):
            row['fold_id']=fold['fold_id'];row['split_hash']=fold['split_hash']
            row['execution_identity']['split_hash']=fold['split_hash']
            row['execution_identity_sha256']=sha(row['execution_identity'])
    audit=result['diagnostics']['validation_audit']
    audit.update(requested_folds=metadata['requested_folds'],
        unobserved_requested_folds=metadata['requested_folds']-len(folds),
        missing_or_failed_folds=metadata['requested_folds']-len(folds))
    for row,fold in zip(audit['folds'],folds):
        row['fold_id']=fold['fold_id'];row['split_hash']=fold['split_hash']
    return result


def guard(rows,results,**kwargs):
    config=dict(baseline_trial_ids=['base'],task_type='regression',metric='rmse',task_metadata={},
        split_info={'kind':'random'},trusted_secondary_plans={})
    config.update(kwargs)
    return adaptive_selection_guard(rows,results,config.pop('proposal_trial_ids',['child']),
        config.pop('baseline_score',2.),config.pop('proposal_score',1.),**config)


class ReserveRetentionTests(unittest.TestCase):
    def test_four_periods_preserve_original_three_period_primary_fit(self):
        X=pd.DataFrame({'period':np.repeat(np.arange(1,5),100),'x':np.arange(400)})
        before=X.copy(deep=True)
        result=assess_reserve_retention(X,np.arange(300),np.arange(200),np.arange(200,300),
            np.arange(300,400),{'kind':'temporal_last_period','details':{'column':'period'},
                                'target_distribution':{'deliberately':'not read'}})
        self.assertFalse(result['use_reserve']);self.assertEqual(result['reason'],'insufficient_training_period_retention')
        self.assertAlmostEqual(result['period_retention'],2/3)
        self.assertTrue(result['fallback_preserves_original_primary_split'])
        self.assertFalse(result['llm_disabled_by_this_policy'])
        self.assertNotIn('target_distribution',result)
        pd.testing.assert_frame_equal(X,before)

    def test_adequate_time_and_iid_keep_prospective_reserve(self):
        X=pd.DataFrame({'period':np.repeat(np.arange(1,11),100),'x':np.arange(1000)})
        result=assess_reserve_retention(X,np.arange(900),np.arange(800),np.arange(800,900),
            np.arange(900,1000),{'kind':'temporal_last_period','details':{'column':'period'}})
        self.assertTrue(result['use_reserve']);self.assertAlmostEqual(result['period_retention'],8/9)
        result=assess_reserve_retention(X,np.arange(800),np.arange(640),np.arange(640,800),
            np.arange(800,1000),{'kind':'random'})
        self.assertTrue(result['use_reserve']);self.assertAlmostEqual(result['row_retention'],.8)

    def test_non_temporal_reference_does_not_reveal_original_stratified_labels(self):
        X=pd.DataFrame({'x':np.arange(1000)})
        parts=(np.arange(640),np.arange(640,800),np.arange(800,1000))
        first=assess_reserve_retention(X,np.arange(799),*parts,
            {'kind':'stratified_random','requested_valid_fraction':.2})
        second=assess_reserve_retention(X,np.arange(200,1000),*parts,
            {'kind':'stratified_random','requested_valid_fraction':.2})
        self.assertEqual(first,second)
        self.assertEqual(first['reference_fit_rows'],800)
        self.assertEqual(first['reference_kind'],'configured_x_only_capacity')
        self.assertNotIn('original_fit_rows',first)
        self.assertNotIn('original_fit_rows_still_present',first)
        self.assertFalse(first['reserved_labels_used'])
        self.assertTrue(first['development_labels_may_stratify_proposed_partitions'])
        for invalid in (True,0,.5,float('nan')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                assess_reserve_retention(X,np.arange(800),*parts,
                    {'kind':'stratified_random','requested_valid_fraction':invalid})

    def test_group_and_exact_duplicate_leaks_refuse_reservation(self):
        X=pd.DataFrame({'x':np.arange(1000)})
        for explicit in (True,False):
            frame=X.copy();groups=None
            if explicit:
                groups=np.arange(1000);groups[900]=0
            else:frame.loc[900,'x']=0
            result=assess_reserve_retention(frame,np.arange(800),np.arange(640),np.arange(640,800),
                np.arange(800,1000),{'kind':'random'},groups=groups)
            self.assertEqual(result['reason'],'prospective_group_or_duplicate_overlap')

    def test_row_retention_cannot_hide_behind_sufficient_period_count(self):
        X=pd.DataFrame({'x':np.arange(1000)})
        result=assess_reserve_retention(X,np.arange(800),np.arange(100),np.arange(100,800),
            np.arange(800,1000),{'kind':'random'})
        self.assertEqual(result['reason'],'insufficient_training_row_retention')

    def test_chronological_order_is_required_and_no_reserve_keeps_llm_enabled(self):
        X=pd.DataFrame({'period':np.arange(1000)})
        result=assess_reserve_retention(X,np.arange(800),np.arange(640),np.arange(800,1000),
            np.arange(640,800),{'kind':'temporal_holdout','details':{'column':'period'}})
        self.assertEqual(result['reason'],'prospective_time_order_unavailable')
        result=assess_reserve_retention(X,np.arange(800),np.arange(800),np.arange(800,1000),[],{'kind':'random'})
        self.assertFalse(result['use_reserve']);self.assertFalse(result['llm_disabled_by_this_policy'])

    def test_controls_and_indices_are_strict(self):
        X=pd.DataFrame({'x':np.arange(1000)})
        for value in (True,0.,1.1,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                assess_reserve_retention(X,np.arange(800),np.arange(640),np.arange(640,800),
                    np.arange(800,1000),{'kind':'random'},min_row_retention=value)
        with self.assertRaises(ValueError):
            assess_reserve_retention(X,[True],[0,1],[2,3],[4,5],{'kind':'random'})


class AdaptiveSelectionTests(unittest.TestCase):
    def test_complete_positive_iid_pairs_allow_only_explicitly_adaptive_receipt(self):
        rows=history();results=[paired(rows)];before=copy.deepcopy((rows,results))
        decision=guard(rows,results)
        self.assertTrue(decision['accepted'],decision)
        self.assertFalse(decision['independent_confirmation']);self.assertFalse(decision['bootstrap_performed'])
        self.assertIsNone(decision['utility_delta_interval']);self.assertFalse(decision['publication_authorized'])
        self.assertEqual((rows,results),before)

    def test_temporal_requires_two_real_earlier_windows(self):
        for periods,expected in ((3,False),(4,True)):
            rows=history();_,_,_,info,plan=temporal_plan(periods)
            result=pair_on_plan(rows,plan)
            decision=guard(rows,[result],split_info=info,trusted_secondary_plans={result['trial_id']:plan})
            self.assertEqual(decision['accepted'],expected,decision)
            if expected:self.assertEqual(decision['checked_recipes'][0]['earlier_rolling_evidence'][0]['actual_windows'],2)
            else:self.assertEqual(decision['reason'],'at_least_two_verified_earlier_rolling_windows_required')

    def test_temporal_saved_claim_is_not_a_trusted_plan(self):
        rows=history();_,_,_,info,plan=temporal_plan();result=pair_on_plan(rows,plan)
        for bad in (None,{}, {'research_pair':([],plan[1])}):
            decision=guard(rows,[result],split_info=info,trusted_secondary_plans=bad)
            self.assertFalse(decision['accepted'])

    def test_temporal_hash_group_time_and_scope_tampering_fail_closed(self):
        rows=history();_,_,_,info,plan=temporal_plan();result=pair_on_plan(rows,plan)
        mutations=[lambda p:p[0][0].update(split_hash='f'*64),
            lambda p:p[0][0].update(group_overlap=1),
            lambda p:p[0][0]['details'].update(train_time_max=100.),
            lambda p:p[1].update(scope='primary_validation'),
            lambda p:p[0][0]['train_idx'].__setitem__(0,9999)]
        for mutation in mutations:
            altered=copy.deepcopy(plan);mutation(altered)
            decision=guard(rows,[result],split_info=info,trusted_secondary_plans={'research_pair':altered})
            self.assertFalse(decision['accepted'],decision)

    def test_any_negative_or_tied_exact_validation_remains_sticky(self):
        for gain in (-.1,0.):
            rows=history();positive=paired(rows);negative=paired(rows,gains=(gain,.2),identity='negative')
            self.assertFalse(guard(rows,[negative,positive])['accepted'])

    def test_code_requires_own_matched_ablation_not_positive_weaker_baseline(self):
        rows=history(code=True);_,_,_,info,plan=temporal_plan()
        generic=pair_on_plan(rows,plan)
        decision=guard(rows,[generic],split_info=info,trusted_secondary_plans={'research_pair':plan})
        self.assertFalse(decision['accepted'])
        ablation=pair_on_plan(rows,plan,identity='ablation',code=True)
        decision=guard(rows,[generic,ablation],split_info=info,trusted_secondary_plans={'ablation':plan})
        self.assertTrue(decision['accepted'],decision)
        self.assertEqual(decision['checked_recipes'][0]['earlier_rolling_evidence'][0]['research_id'],'ablation')

    def test_wrong_primary_pool_unknown_ancestry_and_untrained_models_refused(self):
        mutations=[lambda h:h[0].update(origin='llm'),lambda h:h[1].update(worker_started=False),
            lambda h:h[1].update(purpose='hypothesis_screening'),lambda h:h[1].update(split_hash='other'),
            lambda h:h[1]['candidate'].update(parent_id='missing'),lambda h:h.append(copy.deepcopy(h[0]))]
        for mutation in mutations:
            rows=history();result=paired(rows);mutation(rows)
            self.assertFalse(guard(rows,[result])['accepted'])

    def test_raw_primary_utility_must_strictly_improve(self):
        rows=history();result=paired(rows)
        for value in (2.,2.1,float('nan'),True):
            self.assertFalse(guard(rows,[result],proposal_score=value)['accepted'])
        classification=copy.deepcopy(rows)
        ctx={'task_type':'classification','metric':'macro_f1','task_metadata':{}}
        positive=paired(classification,context=ctx)
        self.assertTrue(guard(classification,[positive],baseline_score=.5,proposal_score=.6,**ctx)['accepted'])
        self.assertFalse(guard(classification,[positive],baseline_score=.6,proposal_score=.5,**ctx)['accepted'])

    def test_research_identity_and_split_metadata_are_not_guessed(self):
        rows=history();result=paired(rows)
        self.assertEqual(guard(rows,[result,copy.deepcopy(result)])["reason"],"ambiguous_research_identity")
        self.assertFalse(guard(rows,[result],metric="macro_f1")["accepted"])
        self.assertFalse(guard(rows,[result],split_info=[])["accepted"])
        _,_,_,info,plan=temporal_plan();result=pair_on_plan(rows,plan)
        for malformed in (None,[],{"column":"period"}):
            altered={**info,"details":malformed}
            if isinstance(malformed,dict):
                wrong=copy.deepcopy(plan);wrong[1]["time_column"]="other"
            else:wrong=plan
            self.assertFalse(guard(rows,[result],split_info=altered,trusted_secondary_plans={"research_pair":wrong})["accepted"])

    def test_atomic_ensemble_cannot_launder_unvalidated_member(self):
        rows=history()
        action={'tool':'propose_blend','member_ids':['base','child'],'weights':[.5,.5]}
        candidate=resolve_ensemble_candidate(action,rows,'regression')
        ensemble={'trial_id':'blend','candidate':candidate,'origin':'llm','status':'ok','score':.8,'utility':-.8,
            'split_hash':'primary','purpose':'primary_search','worker_started':True,'training_completed':True}
        rows.append(ensemble)
        atomic=paired(rows,candidate='blend',identity='atomic')
        self.assertFalse(guard(rows,[atomic],proposal_trial_ids=['blend'])['accepted'])
        own=paired(rows,identity='own')
        decision=guard(rows,[atomic,own],proposal_trial_ids=['blend'])
        self.assertTrue(decision['accepted'],decision)
        negative=paired(rows,identity='negative',gains=(-.1,.2))
        self.assertFalse(guard(rows,[atomic,own,negative],proposal_trial_ids=['blend'])['accepted'])

    def test_atomic_member_mutation_is_not_accepted_by_positive_pair(self):
        rows=history();candidate=resolve_ensemble_candidate({'tool':'propose_blend','member_ids':['base','child'],'weights':[.5,.5]},rows,'regression')
        candidate['ensemble']['members'][0]['recipe']['params']['alpha']=77.
        rows.append({'trial_id':'blend','candidate':candidate,'origin':'llm','status':'ok','score':.8,'utility':-.8,
            'split_hash':'primary','worker_started':True,'training_completed':True})
        results=[paired(rows),paired(rows,candidate='blend',identity='atomic')]
        self.assertFalse(guard(rows,results,proposal_trial_ids=['blend'])['accepted'])


if __name__=='__main__': unittest.main()
