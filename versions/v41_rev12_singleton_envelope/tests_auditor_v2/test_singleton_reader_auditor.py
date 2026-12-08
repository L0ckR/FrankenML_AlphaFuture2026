"""Exact singleton read views; no wire rewriting, API, original-data reads or fits."""
import copy, hashlib, importlib.util, json, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('_rev12_singleton_audit',ROOT/'scripts/audit_v41_rev12_tools_v2.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
class SingletonReaderTests(unittest.TestCase):
    def setUp(self):
        self.tools=audit.private_tools(audit.ARCHIVE_SHA256['v41'])
        self.base,self.modern,self.legacy=self.tools._readers(audit.ARCHIVE_SHA256['v41'])
    def events(self,envelope,purpose='planner'):
        facts=[{'fact_id':'t1:score','value':.5}];payload={'observed_facts':facts}
        payloadsha=hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        evidence={'call':1,'request_sha256':'a'*64,'observed_facts_sha256':digest(facts)}
        events=[{'event':'request','call':1,'purpose':purpose,'request_sha256':'a'*64,'payload_sha256':payloadsha,
            'evidence_summary':{'observed_facts':facts,'observed_facts_sha256':digest(facts)}},
            {'event':'request_context','call':1,'purpose':purpose,'payload_sha256':payloadsha,'payload':payload},
            {'event':'response','call':1,'purpose':purpose,'request_sha256':'a'*64,'status':'ok','response':json.dumps(envelope,ensure_ascii=False)}]
        if purpose=='planner':events[-1]['planner_envelope']=audit.singleton_envelope_receipt(envelope)
        return evidence,events
    def test_object_and_array_preserve_whole_raw_item_hash_index_zero(self):
        raw={'family':'lightgbm','params':{'num_leaves':31},'evidence_claims':[{'fact_id':'t1:score','value':.5}]}
        for container in (raw,[raw]):
            evidence,events=self.events({'candidates':container});before=copy.deepcopy(events)
            parsed,proof,facts=self.modern._wire(evidence,events)
            self.assertEqual(parsed,{'candidates':[raw]});self.assertEqual(events,before)
            self.assertEqual(proof['response_text_sha256'],hashlib.sha256(events[-1]['response'].encode()).hexdigest())
            self.assertEqual(digest(parsed['candidates'][0]),digest(raw))
            self.assertEqual(self.tools._v41_rev12_envelope_proofs[-1]['candidate_index'],0)
    def test_receipt_every_field_and_boolean_schema_are_strict(self):
        for mutate in (lambda r:r.update(schema_version=True),lambda r:r.update(rule='different'),
            lambda r:r.update(raw_envelope_sha256='0'*64),lambda r:r.update(canonical_envelope_sha256='0'*64),
            lambda r:r.update(operations=[]),lambda r:r.update(extra=1)):
            evidence,events=self.events({'candidates':{'family':'lightgbm'}});mutate(events[-1]['planner_envelope'])
            with self.assertRaises(ValueError):self.modern._wire(evidence,events)
        evidence,events=self.events({'candidates':{'family':'lightgbm'}});events[-1].pop('planner_envelope')
        with self.assertRaises(ValueError):self.modern._wire(evidence,events)
    def test_no_salvage_null_emptydict_mixed_multiple_or_both(self):
        for envelope in ({'candidates':None},{'candidates':{}},{'research_actions':{}},{'candidates':[{},'bad']},
            {'candidates':[{},{}]},{'research_actions':[{},{}]}, {'candidates':{'family':'x'},'research_actions':{'tool':'x'}},
            {'candidates':{'family':'x'},'unknown':1}):
            text=json.dumps(envelope)
            for decode in (self.modern._decode,self.legacy.decoded_response):
                with self.assertRaises(ValueError):decode(text)
    def test_duplicate_keys_or_prose_never_gain_legacy_acceptance(self):
        for text in ('{"candidates":[],"candidates":{"family":"x"}}','Prose: {"candidates":{"family":"x"}}'):
            for decode in (self.modern._decode,self.legacy.decoded_response):
                with self.assertRaises(ValueError):decode(text)
    def test_coder_repair_review_objects_are_unchanged(self):
        for purpose,envelope in (('feature_coder',{'feature_code':'def transform(X): return X'}),
            ('repair',{'candidate':{'family':'lightgbm'}}),('review',{'summary':'Measured observations.','evidence_claims':[]})):
            evidence,events=self.events(envelope,purpose=purpose)
            parsed,proof,_=self.modern._wire(evidence,events)
            self.assertEqual(parsed,envelope);self.assertNotIn('planner_envelope',proof)
    def test_planner_container_with_nonplanner_role_cannot_bypass_receipt(self):
        for purpose in ('repair','review','feature_coder','feature_code_repair','feature_hypothesis'):
            evidence,events=self.events({'candidates':{'family':'lightgbm'}})
            for event in events:event['purpose']=purpose
            events[-1].pop('planner_envelope')
            with self.assertRaises(ValueError):self.modern._wire(evidence,events)
        action={'tool':'inspect_ensemble','trial_ids':['t1'],'evidence_claims':[{'fact_id':'t1:score','value':.5}]}
        evidence,events=self.events({'research_actions':action});events[0]['purpose']='review'
        with self.assertRaises(ValueError):self.legacy._request_proof({**action,'evidence_audit':evidence},[events[0]],[events[1]],[events[2]])
    def test_successful_nonplanner_response_must_match_its_exact_role(self):
        for purpose,envelope in (('repair',{'candidate':{'family':'invented'}}),('review',{'decision':'stop'}),('feature_coder',{'feature_code':''})):
            evidence,events=self.events(envelope,purpose=purpose)
            with self.assertRaises(ValueError):self.modern._wire(evidence,events)
    def test_private_future_readers_and_legacy_ensemble_action_match(self):
        action={'tool':'inspect_ensemble','trial_ids':['t1'],'evidence_claims':[{'fact_id':'t1:score','value':.5}]}
        evidence,events=self.events({'research_actions':action});accepted={**action,'evidence_audit':evidence}
        proof=self.legacy._request_proof(accepted,[events[0]],[events[1]],[events[2]])
        self.assertEqual(proof['response_text_sha256'],hashlib.sha256(events[2]['response'].encode()).hexdigest())
        self.assertIn('planner_envelope',proof)
        fresh=self.base._legacy();self.assertEqual(fresh.decoded_response(events[2]['response']),{'research_actions':[action]})
        modern=self.base._private(self.base.prior.__file__,self.base.V29_AUDITOR_SHA256,'_test_fresh_singleton',compact_sites=1)
        self.assertEqual(modern._decode(events[2]['response']),{'research_actions':[action]})
        events[2]['planner_envelope']['operations']=[]
        with self.assertRaises(ValueError):self.legacy._request_proof(accepted,[events[0]],[events[1]],[events[2]])
    def test_family_transfer_raw_action_reconstruction(self):
        action={'tool':'propose_family_transfer','source_trial_id':'t1','family':'lightgbm','params':{},
            'reason':'measured alternative','evidence_claims':[{'fact_id':'t1:score','value':.5}]}
        evidence,events=self.events({'research_actions':action});events.append({'event':'research_action_proposed','action':{**action,'evidence_audit':evidence}})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'llm_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            (path/'trials.json').write_text('[]');(path/'research_results.json').write_text('[]')
            proof=self.tools.audit_family_transfers(path,archive_sha256=audit.ARCHIVE_SHA256['v41'])
            self.assertTrue(proof['integrity']['passed'],proof);self.assertEqual(len(proof['accepted_actions']),1)
            self.assertEqual(proof['accepted_actions'][0]['action'],action)
    def test_pinned_historical_reader_bytes_are_unchanged(self):
        audit.verify_dependencies();self.assertEqual(len(audit.REQUIRED_CHECKS),19)
        # The global historical reader still returns its original raw object.
        self.assertEqual(self.base.prior._decode('{"candidates":{"family":"x"}}'),{'candidates':{'family':'x'}})
if __name__=='__main__':unittest.main(verbosity=2)
