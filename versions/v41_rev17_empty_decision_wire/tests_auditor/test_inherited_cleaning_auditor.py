"""Strict source-bound wire cleaning proof; no network, fits or experiment edits."""
import copy, hashlib, importlib.util, json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('_rev10_cleaning_audit', ROOT/'scripts/audit_v41_rev17_tools.py')
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
VERSION = ROOT/'versions/v41_rev10_cleaning_wire'
PROOF = VERSION/'validation/captured_cleaning_replay_001'
WORK = ROOT/'experiments/v41_rev4_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T003034_e290966fdf8b4744b2cc6f2adf9d15b5'
CODE = 'def transform(X):\n    return X.copy()\n'
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def singleton_fixture(events, accepted):
    """Synthetic current-envelope fixture derived from one historical recipe.

    Does not alter saved bytes or claim that an old response used this envelope.
    Recipe, parent, citations and normalization digests remain unchanged.
    """
    original=copy.deepcopy(accepted['proposal_provenance'])
    response=next(e for e in events if e.get('event')=='response' and e.get('call')==original['call']
        and e.get('request_sha256')==original['request_sha256'])
    with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41']) as (_, llm):
        parsed=llm._extract_json(response['response'])
    values=parsed['candidates'];raw=values[original['proposal_index']] if isinstance(values,list) else values
    accepted['proposal_provenance']['proposal_index']=0
    for event in events:
        if event.get('event')=='proposal_normalized' and event.get('provenance')==original:
            event['provenance']=copy.deepcopy(accepted['proposal_provenance'])
        for item in event.get('accepted',[]):
            if isinstance(item,dict) and item.get('proposal_provenance')==original:
                item['proposal_provenance']=copy.deepcopy(accepted['proposal_provenance'])
    envelope={'candidates':copy.deepcopy(raw)}
    response['response']=json.dumps(envelope,ensure_ascii=False)
    response['planner_envelope']=audit.singleton_envelope_receipt(envelope)
    return raw

class CleaningAuditorTests(unittest.TestCase):
    def setUp(self):
        self.net = patch('socket.socket', side_effect=AssertionError('network denied')); self.net.start(); self.addCleanup(self.net.stop)
        self.env = patch.dict(os.environ, {}, clear=True); self.env.start(); self.addCleanup(self.env.stop)
        self.raw = json.loads((PROOF/'raw_response_parsed.json').read_text())['candidates'][1]
        self.accepted = json.loads((PROOF/'accepted_candidate.json').read_text())
        self.events = [json.loads(l) for l in (WORK/'llm_events.jsonl').read_text().splitlines()]
        self.events += json.loads((PROOF/'derived_planner_events.json').read_text())
        self.trials = {r['trial_id']:r for r in json.loads((WORK/'trials.json').read_text())}
        self.tools = audit.private_tools(audit.ARCHIVE_SHA256['v41'])
        _,self.modern,_ = self.tools._readers(audit.ARCHIVE_SHA256['v41'])
        self.modern._strict_intent_matches = self.modern._intent_matches
        self.raw=singleton_fixture(self.events,self.accepted)
    def proof(self, raw=None, accepted=None, events=None, trials=None):
        return audit.cleaning_wire_normalization_proof(self.raw if raw is None else raw,
            self.accepted if accepted is None else accepted, self.trials if trials is None else trials,
            self.events if events is None else events, self.modern, self.tools)
    def mirror(self, candidate, events):
        events[:] = [e for e in events if not (e.get('event')=='proposal_normalized' and e.get('provenance',{}).get('proposal_index')==0 and e.get('provenance',{}).get('call')==4)]
        events.append({'event':'proposal_normalized','provenance':copy.deepcopy(candidate['proposal_provenance'])})
    def synthetic(self, raw=None, trials=None):
        """Production normalization fixture; saved historical wire is not a new live call."""
        raw=copy.deepcopy(self.raw if raw is None else raw); trials=copy.deepcopy(self.trials if trials is None else trials)
        with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41']) as (_,llm):
            from frankenml_context import resolve_recipe_override
            metadata,_=llm.normalize_child_metadata_wire_proposal(raw)
            canonical,_=llm.normalize_cleaning_wire_proposal(metadata)
            resolved=llm._materialize_parent_code(llm._normalize_feature_request(resolve_recipe_override(canonical,list(trials.values()))),
                {k:r['candidate'] for k,r in trials.items()})
            candidate=llm.sanitize_candidate(resolved); self.assertIsNotNone(candidate)
            candidate['evidence_audit']=copy.deepcopy(self.accepted['evidence_audit'])
            candidate['proposal_provenance']=llm.proposal_normalization_receipt(raw,resolved,candidate,proposal_index=0,
                request=candidate['evidence_audit'])
        events=copy.deepcopy(self.events)
        response=next(e for e in events if e.get('event')=='response' and e.get('call')==4)
        parsed={'candidates':raw};response['response']=json.dumps(parsed,ensure_ascii=False);response['planner_envelope']=audit.singleton_envelope_receipt(parsed)
        self.mirror(candidate,events)
        events=[e for e in events if not (e.get('event')=='proposals' and any(c.get('proposal_provenance',{}).get('proposal_index')==0 for c in e.get('accepted',[])))]
        events.append({'event':'proposals','accepted':[copy.deepcopy(candidate)]})
        return raw,candidate,events,trials
    def test_synthetic_singleton_recipe_proof_and_wrapper(self):
        proof=self.proof();self.assertTrue(proof['passed'],proof)
        self.assertEqual(proof['raw_proposal_sha256'],'ee1403faf1b0c0e3f38fcceb5270512bebaa8200f6714927b8d77f07737b966a')
        self.assertTrue(self.tools._normalization_match(self.raw,self.accepted,self.trials,self.events,self.modern))
        self.assertEqual(len(audit.REQUIRED_CHECKS),19)
    def test_missing_or_invalid_wire_receipt_is_never_legacy_fastpath(self):
        for value in ('absent',None,{},False):
            candidate=copy.deepcopy(self.accepted)
            if value=='absent':candidate['proposal_provenance'].pop('wire_canonicalization')
            else:candidate['proposal_provenance']['wire_canonicalization']=value
            events=copy.deepcopy(self.events);self.mirror(candidate,events)
            with patch.object(self.modern,'_strict_intent_matches',return_value=True):
                self.assertFalse(self.tools._normalization_match(self.raw,candidate,self.trials,events,self.modern),value)
    def test_extraneous_receipt_on_already_canonical_raw_cannot_bypass(self):
        raw,candidate,events,trials=self.synthetic(audit.canonical_cleaning_wire_projection(self.raw)[0])
        candidate['proposal_provenance']['wire_canonicalization']=copy.deepcopy(self.accepted['proposal_provenance']['wire_canonicalization'])
        self.mirror(candidate,events)
        with patch.object(self.modern,'_strict_intent_matches',return_value=True):
            self.assertFalse(self.tools._normalization_match(raw,candidate,trials,events,self.modern))
    def test_every_wire_receipt_field_is_exact(self):
        mutations=[lambda r:r.update(schema_version=2),lambda r:r.update(rule='alias'),
            lambda r:r.update(canonical_proposal_sha256='0'*64),lambda r:r.update(extra=True),
            lambda r:r['operations'].append(copy.deepcopy(r['operations'][0])),
            lambda r:r['operations'][0].update(source_path='params.cleaning'),
            lambda r:r['operations'][0].update(destination_path='features.cleaning'),
            lambda r:r['operations'][0]['source_value'].update(threshold=9)]
        for mutate in mutations:
            candidate=copy.deepcopy(self.accepted);mutate(candidate['proposal_provenance']['wire_canonicalization'])
            events=copy.deepcopy(self.events);self.mirror(candidate,events)
            self.assertFalse(self.proof(accepted=candidate,events=events)['passed'])
    def test_missing_and_duplicated_mirror_fail(self):
        mirror=next(e for e in self.events if e.get('event')=='proposal_normalized' and e.get('provenance')==self.accepted['proposal_provenance'])
        for events in ([e for e in self.events if e is not mirror],self.events+[copy.deepcopy(mirror)]):
            self.assertFalse(self.proof(events=events)['passed'])
    def test_raw_response_index_request_hash_and_claims_fail_closed(self):
        for field in ('raw_proposal_sha256','request_sha256','resolved_recipe_sha256','normalized_recipe_sha256'):
            candidate=copy.deepcopy(self.accepted);candidate['proposal_provenance'][field]='0'*64
            events=copy.deepcopy(self.events);self.mirror(candidate,events)
            self.assertFalse(self.proof(accepted=candidate,events=events)['passed'],field)
        for mutation in ('index','response','context','claim','parent'):
            candidate=copy.deepcopy(self.accepted);events=copy.deepcopy(self.events)
            if mutation=='index':candidate['proposal_provenance']['proposal_index']=1
            if mutation=='response':next(e for e in events if e.get('event')=='response' and e.get('call')==4)['response']='{"candidates":[]}'
            if mutation=='context':next(e for e in events if e.get('event')=='request_context' and e.get('call')==4)['payload']['task']['metric']='other'
            if mutation=='claim':candidate['evidence_claims'][0]['value']=-99
            if mutation=='parent':candidate['parent_id']='not_observed'
            self.assertFalse(self.proof(accepted=candidate,events=events)['passed'],mutation)
    def test_changed_recipe_value_cannot_be_resealed_as_cleaning_location(self):
        for key in ('cleaning','params','features'):
            candidate=copy.deepcopy(self.accepted)
            if key=='cleaning':candidate[key]['threshold']=4.
            if key=='params':candidate[key]['num_leaves']=17
            if key=='features':candidate[key]['missing_count']=not candidate[key].get('missing_count',False)
            candidate['proposal_provenance']['normalized_recipe_sha256']=digest({k:v for k,v in candidate.items() if k in self.tools._RECIPE_KEYS})
            events=copy.deepcopy(self.events);self.mirror(candidate,events)
            self.assertFalse(self.proof(accepted=candidate,events=events)['passed'],key)
    def test_legacy_decoder_cannot_accept_prose_duplicate_keys_or_boolean_schema(self):
        for kind in ('prose','duplicate','boolean_schema'):
            candidate=copy.deepcopy(self.accepted);events=copy.deepcopy(self.events)
            response=next(e for e in events if e.get('event')=='response' and e.get('call')==4)
            if kind=='prose':response['response']='Here is the result: '+response['response']
            if kind=='duplicate':
                raw=json.loads(response['response']);response['response']='{"candidates":[],"candidates":'+json.dumps(raw['candidates'])+'}'
            if kind=='boolean_schema':candidate['proposal_provenance']['schema_version']=True;self.mirror(candidate,events)
            self.assertFalse(self.proof(accepted=candidate,events=events)['passed'],kind)
    def test_exact_projection_duplicates_and_other_locations(self):
        for value in (None,{}, {'method':'iqr'}):
            for child in (True,False):
                value=copy.deepcopy(value);container={'features':{'cleaning':value},'cleaning':value}
                raw={'parent_id':'x','overrides':container} if child else container
                with self.assertRaises(ValueError):audit.canonical_cleaning_wire_projection(raw)
        raw={'features':{'row_cleaning':{'method':'iqr'}},'params':{'cleaning':{'method':'iqr'}}}
        self.assertEqual(audit.canonical_cleaning_wire_projection(raw),(raw,[]))
    def test_partial_null_delete_empty_patch_match_exact_old_inheritance(self):
        trials=copy.deepcopy(self.trials);trials[self.raw['parent_id']]['candidate']['cleaning']={'method':'iqr','threshold':8.,'action':'downweight','max_fraction':.07,'columns':'auto','downweight_factor':.4}
        for value in ({'max_fraction':.03},None,{'$delete':True},{}):
            raw=copy.deepcopy(self.raw);raw['overrides']['features']['cleaning']=value
            r,c,e,t=self.synthetic(raw,trials);p=self.proof(r,c,e,t);self.assertTrue(p['passed'],p)
    def test_cleaning_combines_with_exact_inherited_code_request_and_deletion(self):
        for mode in ('inherit','reference','delete','replace_request','nested_request','clear_request'):
            trials=copy.deepcopy(self.trials);trials[self.raw['parent_id']]['candidate'].update(feature_code=CODE,feature_request='old request')
            raw=copy.deepcopy(self.raw)
            if mode=='reference':raw['overrides']['feature_code_sha256']=hashlib.sha256(CODE.encode()).hexdigest()
            if mode=='delete':raw['overrides']['feature_code']={'$delete':True}
            if mode=='replace_request':raw['overrides']['feature_request']='new request'
            if mode=='nested_request':raw['overrides']['features']['feature_request']='new request';raw['overrides']['feature_request']=None
            if mode=='clear_request':raw['overrides']['feature_request']={'$delete':True}
            r,c,e,t=self.synthetic(raw,trials);p=self.proof(r,c,e,t);self.assertTrue(p['passed'],(mode,p))
            if mode=='delete':self.assertNotIn('feature_code',c);self.assertNotIn('feature_request',c)
            if mode in ('replace_request','nested_request'):self.assertNotIn('feature_code',c)
    def test_forged_code_reference_or_arbitrary_postplanner_source_fails(self):
        raw=copy.deepcopy(self.raw);raw['overrides']['feature_code_sha256']='0'*64
        with self.assertRaises(ValueError):self.synthetic(raw)
        candidate=copy.deepcopy(self.accepted);candidate['feature_code']=CODE
        self.assertFalse(self.proof(accepted=candidate)['passed'])
    def coder_fixture(self):
        raw=copy.deepcopy(self.raw);raw['overrides']['feature_request']='Copy the input rows.'
        raw,initial,events,trials=self.synthetic(raw)
        accepted=copy.deepcopy(initial);accepted['feature_code']=CODE
        payload={'candidate':copy.deepcopy(initial),'observed_facts':[]}
        payload_sha=hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
        request={'event':'request','call':5,'request_sha256':'b'*64,'payload_sha256':payload_sha,
            'purpose':'feature_coder','evidence_summary':{'observed_facts':[]}}
        events.extend([request,{'event':'request_context','call':5,'payload_sha256':payload_sha,'payload':payload},
            {'event':'response','call':5,'request_sha256':'b'*64,'status':'ok','response':json.dumps({'feature_code':CODE}), 'response_model':'synthetic-offline'},
            {'event':'feature_code','candidate':copy.deepcopy(accepted)}])
        return raw,accepted,events,trials
    def test_later_coder_needs_exact_source_request_context_response_and_acceptance(self):
        r,c,e,t=self.coder_fixture();p=self.proof(r,c,e,t);self.assertTrue(p['passed'],p)
        self.assertEqual(p['subsequent_coder_proof']['feature_code_sha256'],hashlib.sha256(CODE.encode()).hexdigest())
        for kind in ('request','response','feature_code','proposals','context_candidate','source'):
            events=copy.deepcopy(e);candidate=copy.deepcopy(c)
            if kind in ('request','response'):events=[x for x in events if not(x.get('event')==kind and x.get('call')==5)]
            if kind in ('feature_code','proposals'):events=[x for x in events if x.get('event')!=kind]
            if kind=='context_candidate':next(x for x in events if x.get('event')=='request_context' and x.get('call')==5)['payload']['candidate']['params']['num_leaves']=999
            if kind=='source':candidate['feature_code']=CODE+'# changed\n'
            self.assertFalse(self.proof(r,candidate,events,t)['passed'],kind)
    def test_coder_optional_metadata_uses_exact_production_schema_without_becoming_evidence(self):
        r,c,e,t=self.coder_fixture()
        response=next(x for x in e if x.get('event')=='response' and x.get('call')==5)
        response['response']=json.dumps({'feature_code':CODE,'explanation':'Non-executable optional text.'})
        p=self.proof(r,c,e,t);self.assertTrue(p['passed'],p)
        self.assertNotIn('explanation',p['subsequent_coder_proof'])

if __name__=='__main__':unittest.main(verbosity=2)
