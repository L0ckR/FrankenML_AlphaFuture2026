"""Exact-recipe policy contracts; synthetic metadata, no model/API/data fits."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve()
ROOT=next(p for p in HERE.parents if (p/'src/frankenml_candidates.py').is_file())
sys.path[:0]=[str(HERE.parents[1]/'src'),str(ROOT/'src')]
from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_decisions import build_decision_state, candidate_decision, decision_options

CONTEXT={'task_type':'regression','metric':'rmse','task_metadata':{}}


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def records():
    return [
        {'trial_id':'base','status':'ok','score':10.,'utility':-10.,'split_hash':'primary',
         'candidate':{'family':'lightgbm','params':{'num_leaves':31},'features':{}},'origin':'builtin'},
        {'trial_id':'child','status':'ok','score':9.,'utility':-9.,'split_hash':'primary',
         'candidate':{'family':'lightgbm','params':{'num_leaves':15},'features':{},'parent_id':'base'},'origin':'llm'}]


def paired(history=None,gains=(.5,.25),context=None,identity='research_0',candidate='child',baseline='base'):
    context=context or CONTEXT;history=history or records();index={r['trial_id']:r for r in history}
    result={'trial_id':identity,'tool':'validate_recipe_pair','status':'ok',
        'action':{'tool':'validate_recipe_pair','trial_id':candidate,'baseline_trial_id':baseline},
        'validation_plan':{'available':True,'folds_created':len(gains)},'evaluations':{'candidate':[],'baseline':[]}}
    summary=[]
    for i,gain in enumerate(gains):
        fold='f'+str(i);split='secondary'+str(i)
        for side,trial in (('candidate',candidate),('baseline',baseline)):
            execution={'recipe':effective_config(index[trial]['candidate'],**context),'split_hash':split,
                'seed':2026,'threads':1,'memory_mb':1024,'time_cap_seconds':30.}
            score=10. if side=='baseline' else 10.-gain if context['metric']=='rmse' else 10.+gain
            result['evaluations'][side].append({'fold_id':fold,'split_hash':split,'fit_trial_id':identity+'_'+fold+'_'+side,
                'status':'ok','score':score,'metric':context['metric'],'execution_identity':execution,
                'execution_identity_sha256':sha(execution)})
        summary.append({'fold_id':fold,'split_hash':split,'candidate_status':'ok','parent_status':'ok','utility_gain':gain})
    result['diagnostics']={'validation_audit':{'available':True,'paired_folds':len(gains),
        'missing_or_failed_folds':0,'folds':summary,'mean_utility_gain':sum(gains)/len(gains),'min_utility_gain':min(gains)}}
    return result


def row(history,results,context=None,trial='child'):
    state=build_decision_state(history,results,**(context or CONTEXT))
    return state,state['recipes'][state['trials'][trial]]


class DecisionStateTests(unittest.TestCase):
    def test_primary_only_has_no_promotion_permission_and_citations_do_not_change_state(self):
        h=records();before=copy.deepcopy(h)
        state,child=row(h,[])
        self.assertEqual(child['state'],'primary_only')
        self.assertFalse(child['eligible_for_final_comparison'])
        view=decision_options(state,[{'fact_id':'child:score','value':9.}])
        self.assertTrue(any(v['evidence_available'] for v in view['items']))
        self.assertFalse(any(v['publication_authorized'] for v in view['items']))
        self.assertEqual(h,before)

    def test_complete_positive_pairs_confirm_only_exact_recipe(self):
        h=records();r=paired(h);before=copy.deepcopy((h,r))
        state,child=row(h,[r])
        self.assertEqual(child['state'],'secondary_confirmed')
        self.assertTrue(child['eligible_for_final_comparison'])
        self.assertFalse(child['publication_authorized'])
        self.assertEqual((h,r),before)
        self.assertEqual(child['comparisons'][0]['source_sha256'],sha(r))
        self.assertFalse(candidate_decision(h[1]['candidate'],state)['requires_revalidation'])
        different=copy.deepcopy(h[1]['candidate']);different['params']['num_leaves']=16
        self.assertEqual(candidate_decision(different,state)['state'],'untested')
        self.assertTrue(candidate_decision(different,state)['requires_revalidation'])

    def test_mixed_zero_and_negative_cannot_be_llm_passed(self):
        for gains in ((1.,-.1),(0.,.3),(-.1,-.2)):
            with self.subTest(gains=gains):
                r=paired(gains=gains)
                r['acceptance']={'evaluation':'passed'}
                r['acceptance_criterion']={'minimum_utility_gain':-100.,'require_all_folds':False}
                _,child=row(records(),[r])
                self.assertEqual(child['state'],'rejected')
                self.assertFalse(child['eligible_for_final_comparison'])

    def test_positive_criterion_can_tighten_but_not_relax_policy(self):
        r=paired();r['acceptance_criterion']={'minimum_utility_gain':.4,'require_all_folds':False}
        self.assertEqual(row(records(),[r])[1]['state'],'rejected')

    def test_failed_partial_duplicate_and_hash_mismatch_are_inconclusive(self):
        changes=[lambda r:r['evaluations']['candidate'][0].update(status='timeout'),
            lambda r:r.update(budget_stopped_before_fold='f1'),
            lambda r:r['validation_plan'].update(folds_created=3),
            lambda r:r['evaluations']['baseline'][1].update(fold_id='f0'),
            lambda r:r['evaluations']['candidate'][0].update(execution_identity_sha256='wrong'),
            lambda r:r['evaluations']['candidate'][0].update(metric='mae'),
            lambda r:r['diagnostics']['validation_audit']['folds'][0].update(utility_gain=999),
            lambda r:r['validation_plan'].update(folds_created=True)]
        for change in changes:
            with self.subTest(change=change):
                r=paired();change(r)
                self.assertEqual(row(records(),[r])[1]['state'],'inconclusive')

    def test_resources_and_actual_recipe_must_match_even_with_rehashed_metadata(self):
        for path,value in (('threads',2),('split_hash','other'),('recipe',{'family':'other'})):
            with self.subTest(path=path):
                r=paired();entry=r['evaluations']['candidate'][0]
                entry['execution_identity'][path]=value
                entry['execution_identity_sha256']=sha(entry['execution_identity'])
                self.assertEqual(row(records(),[r])[1]['state'],'inconclusive')

    def test_integer_count_and_float_fraction_are_distinct_in_execution_identity(self):
        h=records();h[1]['candidate']={'family':'extra_trees','params':{'max_features':1.0},'features':{},'parent_id':'base'}
        r=paired(h);e=r['evaluations']['candidate'][0]
        e['execution_identity']['recipe']['params']['max_features']=1
        e['execution_identity_sha256']=sha(e['execution_identity'])
        self.assertEqual(row(h,[r])[1]['state'],'inconclusive')

    def test_negative_evidence_is_not_erased_by_convenient_later_comparison(self):
        h=records();negative=paired(h,gains=(-.1,.2));positive=paired(h,identity='research_1')
        _,child=row(h,[negative,positive])
        self.assertEqual(child['state'],'rejected')
        self.assertEqual(len(child['comparisons']),2)

    def test_incomplete_research_can_be_resolved_by_complete_remeasurement(self):
        h=records();partial=paired(h);partial['status']='error'
        _,child=row(h,[partial,paired(h,identity='research_1')])
        self.assertEqual(child['state'],'secondary_confirmed')
        self.assertEqual(child['comparisons'][0]['state'],'inconclusive')

    def test_changed_descendant_reopens_and_own_confirmation_resolves_it(self):
        h=records();negative=paired(h,gains=(-.2,-.1))
        new=copy.deepcopy(h[1]);new['trial_id']='descendant';new['candidate']['parent_id']='child'
        new['candidate']['params']['num_leaves']=17;h.append(new)
        state,_=row(h,[negative]);receipt=candidate_decision(new['candidate'],state)
        self.assertEqual(receipt['state'],'primary_only')
        self.assertEqual(receipt['negative_ancestor_refs'][0]['trial_id'],'child')
        self.assertTrue(receipt['requires_revalidation'])
        self.assertFalse(receipt['eligible_for_final_comparison'])
        state,_=row(h,[negative,paired(h,identity='research_1',candidate='descendant')])
        receipt=candidate_decision(new['candidate'],state)
        self.assertEqual(receipt['state'],'secondary_confirmed')
        self.assertFalse(receipt['requires_revalidation'])

    def test_unsupervised_and_ranking_do_not_get_supervised_quality_passes(self):
        for task,metric in (('clustering','silhouette'),('anomaly_detection','roc_auc'),('ranking','ndcg@10')):
            with self.subTest(task=task):
                h=records();ctx={**CONTEXT,'task_type':task,'metric':metric}
                state,child=row(h,[paired()],ctx)
                self.assertEqual(child['state'],'inconclusive')
                self.assertFalse(child['eligible_for_final_comparison'])
                self.assertIn('quality_scope',state)

    def test_exact_locked_code_ablation_can_confirm_but_cannot_change_model_settings(self):
        h=records();h[1]['candidate']['feature_code']='def transform(X):\n    return X.copy()\n'
        virtual=copy.deepcopy(h[1]);virtual['trial_id']='without_code';virtual['candidate'].pop('feature_code')
        r=paired(h+[virtual],baseline='without_code')
        r.update(tool='ablate_feature_code',baseline_recipe=virtual['candidate'],baseline_record_id='without_code')
        r['action']={'tool':'ablate_feature_code','trial_id':'child'}
        self.assertEqual(row(h,[r])[1]['state'],'secondary_confirmed')
        r['baseline_recipe']['params']['num_leaves']=99
        self.assertEqual(row(h,[r])[1]['state'],'inconclusive')

    def test_scope_conflicts_and_noncanonical_metadata_fail_closed(self):
        h=records();other=copy.deepcopy(h[1]);other.update(trial_id='different_split',split_hash='other');h.append(other)
        self.assertEqual(row(h,[paired()])[1]['state'],'inconclusive')
        h=records();h[1]['score']=float('nan')
        with self.assertRaises(ValueError):
            build_decision_state(h,[],**CONTEXT)

    def test_missing_origin_or_primary_context_cannot_confirm(self):
        for key,value in (('trial_id',None),('tool','ablate_feature_code')):
            with self.subTest(key=key):
                r=paired();r[key]=value
                self.assertEqual(row(records(),[r])[1]['state'],'inconclusive')
        h=records();h[1].pop('split_hash')
        self.assertEqual(row(h,[paired(h)])[1]['state'],'inconclusive')
        h=records();h[1]['score']=None
        self.assertEqual(row(h,[paired(h)])[1]['state'],'inconclusive')

    def test_secondary_records_never_masquerade_as_primary_measurements(self):
        h=records();h[1]['purpose']='secondary_validation'
        state=build_decision_state(h,[paired()],**CONTEXT)
        self.assertNotIn('child',state['trials'])
        self.assertEqual(state['evidence_issues'][0]['reason'],'unknown_candidate_trial')

    def test_options_are_bounded_and_never_invent_delivered_fact_ids(self):
        state,_=row(records(),[paired(gains=(-.1,-.2))])
        view=decision_options(state,[{'fact_id':'unrelated:score','value':0}],maximum=1)
        self.assertEqual(len(view['items']),1)
        self.assertEqual(view['omitted_count'],1)
        self.assertEqual(view['items'][0]['options'],['inspect','retain_baseline'])
        self.assertFalse(view['items'][0]['evidence_available'])
        self.assertEqual(view,decision_options(state,[{'fact_id':'unrelated:score','value':0}],maximum=1))
        with self.assertRaises(ValueError):decision_options(state,[],maximum=True)


if __name__=='__main__':unittest.main()
