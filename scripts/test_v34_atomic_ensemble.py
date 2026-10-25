"""Metadata-only adversarial replay of the already completed V33 tiny fixture."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import audit_v34_atomic_ensemble as audit

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'versions/v33_adaptive_evidence/validation/whole_blend_final/positive/task/frankenml_runs'
ARCHIVE = ROOT / 'submissions/frankenml_solution_v33_adaptive_evidence_candidate_flat.zip'


class AtomicAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        original = next(FIXTURE.iterdir())
        self.work = Path(self.temp.name) / original.name
        self.work.mkdir()
        # No arrays, task files, CSVs, models or model code copied/read.
        for source in original.rglob('*'):
            if source.is_file() and source.suffix in {'.json', '.jsonl'}:
                target = self.work / source.relative_to(original)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source,target)
        self.trials = self.read('trials.json')
        self.identity = self.trials[-1]['trial_id']

    def tearDown(self):
        self.temp.cleanup()

    def read(self,path):
        return json.loads((self.work/path).read_text())

    def write(self,path,value):
        (self.work/path).write_text(json.dumps(value,allow_nan=False))

    def run_audit(self):
        return audit.audit(self.work,ARCHIVE,audit.V33_ARCHIVE_SHA256)

    def rejected(self):
        value = self.run_audit()
        self.assertFalse(value['integrity']['passed'],value)
        self.assertFalse(value['resolved_legacy_errors'])
        self.assertFalse(value['resolved_modern_errors'])
        return value

    def test_real_saved_exact_whole_blend_proof_and_weak_component(self):
        result = self.run_audit()
        self.assertTrue(result['integrity']['passed'],result['integrity'])
        self.assertEqual(result['selected_atomic_ids'],[self.identity])
        self.assertEqual(len(result['verified_physical_ids']),4)
        self.assertTrue(all(p['passed'] for p in result['proofs'][0]['pairs']))
        self.assertTrue(any(not m['standalone_eligible'] for m in result['proofs'][0]['members']))
        self.assertEqual(result['live_llm_actions_added'],0)
        self.assertTrue(all(e['detail']=='atomic recipe lacks exact compiled LLM action' for e in result['resolved_legacy_errors']))
        self.assertFalse(any(Path(p).suffix not in {'.json','.jsonl'} for p in result['source_hashes']))

    def test_unknown_archive_and_changed_source_cannot_authorize(self):
        result = audit.audit(self.work,ARCHIVE,'0'*64)
        self.assertFalse(result['integrity']['passed'])
        with tempfile.NamedTemporaryFile(suffix='.zip') as changed:
            changed.write(ARCHIVE.read_bytes()+b'tamper');changed.flush()
            self.assertFalse(audit.audit(self.work,changed.name,audit.V33_ARCHIVE_SHA256)['integrity']['passed'])

    def test_exact_v34_binding_preserves_atomic_core_without_relabeling_old_execution(self):
        candidate=ROOT/'submissions/frankenml_solution_v34_source_transfer_candidate_flat.zip'
        inventory=audit._archive(candidate,audit.V34_ARCHIVE_SHA256)
        self.assertTrue(inventory)
        # The new release is permitted, but V33 workers cannot claim they ran it.
        result=audit.audit(self.work,candidate,audit.V34_ARCHIVE_SHA256)
        self.assertFalse(result['integrity']['passed'])
        self.assertFalse(result['resolved_legacy_errors'])
        self.assertIn('executed_source_inventory_differs_from_archive',str(result['integrity']['errors']))

    def test_posthoc_weights_or_unbound_proposal_rejected(self):
        proposal=self.read('automatic_ensemble_proposal.json')
        proposal['candidate']['ensemble']['weights']=[.5,.5]
        self.write('automatic_ensemble_proposal.json',proposal)
        self.rejected()

    def test_member_recipe_or_missing_ancestor_rejected(self):
        candidate=self.trials[-1]['candidate']
        candidate['ensemble']['members'][1]['recipe']['params']['alpha']=999.
        self.write('trials.json',self.trials)
        self.rejected()

    def test_weak_quality_is_allowed_but_invalid_ancestor_is_not(self):
        state=self.read('decision_state.json')
        source=self.trials[-1]['candidate']['reference_ids'][0]
        state['recipes'][state['trials'][source]]['fatal_validity_failure']=True
        self.write('decision_state.json',state)
        self.rejected()

    def test_forged_builtin_llm_receipt_is_not_a_schema_extension(self):
        candidate=self.trials[-1]['candidate'];candidate['evidence_audit']={'call':1,'request_sha256':'a'*64}
        self.write('trials.json',self.trials)
        proposal=self.read('automatic_ensemble_proposal.json');proposal['candidate']=candidate
        self.write('automatic_ensemble_proposal.json',proposal)
        self.rejected()

    def test_secondary_source_hash_and_missing_pair_rejected(self):
        rows=self.read('research_results.json')
        rows[0]['evaluations']['candidate'][0]['source_record_sha256']='0'*64
        self.write('research_results.json',rows)
        self.rejected()
        self.write('research_results.json',[])
        self.rejected()

    def test_changed_capacity_cannot_borrow_old_positive_pair(self):
        rows=self.read('research_results.json')
        row=rows[0]['evaluations']['candidate'][0]
        row['execution_identity']['time_cap_seconds']+=1
        row['execution_identity_sha256']=audit.digest(row['execution_identity'])
        self.write('research_results.json',rows)
        self.rejected()

    def test_partial_fit_status_ok_is_not_completion(self):
        fit_id=self.read('research_results.json')[0]['evaluations']['candidate'][0]['fit_trial_id']
        fit=self.read('research_fits/'+fit_id+'/evidence.json')
        fit['metadata']['cooperative_deadline_reached']=True
        self.write('research_fits/'+fit_id+'/evidence.json',fit)
        rows=self.read('research_results.json');rows[0]['evaluations']['candidate'][0]['source_record_sha256']=audit.digest(fit)
        self.write('research_results.json',rows)
        self.rejected()

    def test_final_guard_or_refit_change_rejected(self):
        selection=self.read('selection.json');selection['selection_guard']['decision']['accepted']=False
        self.write('selection.json',selection)
        self.rejected()

    def test_confirmation_score_arithmetic_must_agree(self):
        selection=self.read('selection.json');selection['selection_guard']['decision']['utility_delta']+=1.
        self.write('selection.json',selection)
        self.rejected()

    def test_refit_preserves_whole_recipe_and_actual_physical_record(self):
        rows=self.read('refits.json');rows[0]['candidate']['ensemble']['weights']=[.5,.5]
        self.write('refits.json',rows)
        self.rejected()

    def test_publication_cannot_reference_partial_or_different_refit(self):
        publication=self.read('submission_state.json');publication['members'][0]['fit_evidence_sha256']='0'*64
        publication['state_sha256']=audit.digest({k:v for k,v in publication.items() if k!='state_sha256'})
        self.write('submission_state.json',publication)
        self.rejected()

    def test_negative_whole_pair_cannot_be_selected_despite_good_members(self):
        rows=self.read('research_results.json')
        result=rows[0]
        for index,row in enumerate(result['evaluations']['candidate']):
            base=result['evaluations']['baseline'][index]
            row['score']=base['score']+.1
            path='research_fits/'+row['fit_trial_id']+'/evidence.json'
            fit=self.read(path);fit['score']=row['score'];fit['utility']=-row['score']
            self.write(path,fit);row['source_record_sha256']=audit.digest(fit)
            summary=result['diagnostics']['validation_audit']['folds'][index]
            summary.update(candidate_score=row['score'],candidate_utility=-row['score'],utility_gain=-.1)
        self.write('research_results.json',rows)
        value=self.rejected()
        self.assertIn('positive_own_pairs',value['integrity']['errors'][0]['detail'])

    def test_no_builtin_does_not_require_unused_research_files(self):
        self.write('trials.json',self.trials[:-1])
        for name in ['research_results.json','decision_state.json','refits.json','automatic_ensemble_proposal.json']:
            (self.work/name).unlink()
        value=self.run_audit()
        self.assertTrue(value['integrity']['passed'],value['integrity'])
        self.assertEqual(value['verified_primary_ids'],[])
        self.assertEqual(value['resolved_legacy_errors'],[])

    def test_truthful_nonselected_failed_attempt_has_origin_but_no_quality_proof(self):
        primary=self.trials[-1]
        primary.update(status='error',training_started=False,training_completed=False,error='Incomplete worker result')
        primary.pop('metadata',None)
        self.write('trials.json',self.trials)
        self.write('trials/'+self.identity+'/evidence.json',primary)
        worker=self.read('trials/'+self.identity+'/result.json')
        worker['metadata']['fit_capacity_complete']=False
        worker['metadata']['cooperative_deadline_reached']=True
        self.write('trials/'+self.identity+'/result.json',worker)
        state=self.read('decision_state.json')
        state['recipes'][state['trials'][self.identity]].update(eligible_for_final_comparison=False,admission_state='untested')
        self.write('decision_state.json',state)
        self.write('research_results.json',[])
        shutil.rmtree(self.work/'research_fits')
        self.write('refits.json',[])
        anchor=state['admission_context']['anchor_trial_id']
        publication=self.read('submission_state.json');publication['members']=[{'trial_id':anchor,'weight':1.}]
        self.write('submission_state.json',publication)
        selection=self.read('selection.json');selection['selection_guard']['eligible_trial_ids']=[anchor]
        self.write('selection.json',selection)
        events=[json.loads(x) for x in (self.work/'events.jsonl').read_text().splitlines()]
        for e in events:
            if e.get('event')=='automatic_blend_primary_completed':e['status']='error'
        (self.work/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
        value=self.run_audit()
        self.assertTrue(value['integrity']['passed'],value['integrity'])
        self.assertEqual(value['selected_atomic_ids'],[])
        self.assertTrue(value['proofs'][0]['diagnostic_only'])
        self.assertFalse(value['proofs'][0]['primary_training_complete'])
        self.assertFalse(value['proofs'][0]['physical'][0]['complete'])
        self.assertEqual(value['proofs'][0]['pairs'],[])

    def test_failed_historical_ancestor_is_bound_without_becoming_completed_member(self):
        parent=copy.deepcopy(self.trials[0]);identifier='failed_ancestor'
        parent.update(trial_id=identifier,status='error',training_completed=False,score=None,utility=None,
            error='controlled historical failed attempt',semantic_fingerprint='deadbeef01234567')
        parent['execution'].update(status='error',returncode=1)
        parent['candidate']['params']['alpha']=1234.
        parent['effective_config']['params']['alpha']=1234.
        directory=self.work/'trials'/identifier;directory.mkdir()
        original='trials/'+self.trials[0]['trial_id']
        request=self.read(original+'/request.json');request['candidate']=parent['candidate']
        self.write('trials/'+identifier+'/request.json',request)
        self.write('trials/'+identifier+'/execution.json',parent['execution'])
        self.write('trials/'+identifier+'/evidence.json',parent)
        child=self.trials[0];child['candidate']['parent_id']=identifier
        request=self.read(original+'/request.json');request['candidate']=child['candidate']
        self.write(original+'/request.json',request);self.write(original+'/evidence.json',child)
        self.write('trials.json',[parent]+self.trials)
        state=self.read('decision_state.json');state['trials'][identifier]=parent['semantic_fingerprint']
        receipt=copy.deepcopy(state['recipes'][state['trials'][child['trial_id']]])
        receipt.update(recipe_fingerprint=parent['semantic_fingerprint'],primary_trial_ids=[identifier],
            primary_success_ids=[],primary_failure_ids=[identifier],eligible_for_final_comparison=False)
        state['recipes'][parent['semantic_fingerprint']]=receipt
        self.write('decision_state.json',state)
        result=self.run_audit()
        self.assertTrue(result['integrity']['passed'],result['integrity'])
        self.assertIn(identifier,result['proofs'][0]['ancestry'])
        self.assertNotIn(identifier,result['verified_physical_ids'])
        self.assertEqual(result['live_llm_actions_added'],0)
        # A historical failure is allowed, but leakage/invalid ancestry is not.
        receipt['fatal_validity_failure']=True;self.write('decision_state.json',state)
        self.rejected()

    def test_json_duplicate_keys_and_nonfinite_numbers_fail_closed(self):
        proposal=self.work/'automatic_ensemble_proposal.json'
        raw=proposal.read_text()
        proposal.write_text('{"trial_id":"bad",'+raw[1:])
        self.rejected()
        proposal.write_text(raw.replace('30.0','1e999',1))
        self.rejected()


if __name__=='__main__':
    unittest.main()
