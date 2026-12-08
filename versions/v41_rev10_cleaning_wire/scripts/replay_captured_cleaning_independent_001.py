"""Exact archive offline replay of preserved raw provider response; never calls APIs or fits."""
from pathlib import Path
import copy, datetime, hashlib, importlib.util, json, os, sys, tempfile, time, zipfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
VERSION = ROOT / 'versions/v41_rev10_cleaning_wire'
WORK = ROOT / 'experiments/v41_rev4_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_regression/task/frankenml_runs/20261025T003034_e290966fdf8b4744b2cc6f2adf9d15b5'
ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip'
EXPECTED = '334ce36c1274bd3e0db149dbb1a565085b59ea9aa97ae67c25b5289f05aa0b6d'
OUT = VERSION / 'validation/captured_cleaning_replay_001'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path': str(Path(p).resolve()), 'sha256': sha(p)}
def digest(v): return hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
def write(p, value):
    with Path(p).open('x') as f: json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')

def main():
    assert sha(ARCHIVE) == EXPECTED
    events = [json.loads(line) for line in (WORK/'llm_events.jsonl').read_text().splitlines()]
    request = next(e for e in events if e['event'] == 'request' and e.get('call') == 4)
    response = next(e for e in events if e['event'] == 'response' and e.get('call') == 4)
    payload = next(e['payload'] for e in events if e['event'] == 'request_context' and e.get('call') == 4)
    history = json.loads((WORK/'trials.json').read_text()); profile = json.loads((WORK/'profile.json').read_text())
    assert len(history) == 7
    parent = next(h for h in history if h['trial_id'] == 't006_09f394ff')
    OUT.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(prefix='rev10-cleaning-replay-') as directory:
        temp = Path(directory); source = temp/'source'; source.mkdir()
        with zipfile.ZipFile(ARCHIVE) as archive:
            inventory = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
            assert len(inventory) == 57; archive.extractall(source)
        sys.path.insert(0, str(source))
        from frankenml_llm import Planner, _extract_json, request_evidence_summary, normalize_cleaning_wire_proposal
        from frankenml_providers import request_parts, canonical_wire_sha256
        from frankenml_research import make_observed_facts, validate_evidence_claims
        from frankenml_context import RECIPE_KEYS
        from frankenml_candidates import effective_config
        with patch('socket.socket', side_effect=AssertionError('network denied')), patch.dict(os.environ, {
                'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_LLM_WIRE_POLICY':'baseline',
                'FRANKEN_LLM_THINKING':'default','FRANKEN_BUDGET_MODE':'time'}, clear=True):
            raw = _extract_json(response['response']); original = copy.deepcopy(raw)
            assert len(raw['candidates']) == 2 and digest(raw['candidates'][1]) == 'ee1403faf1b0c0e3f38fcceb5270512bebaa8200f6714927b8d77f07737b966a'
            probe = Planner(payload['task'], temp/'probe', time.monotonic()+1000, enabled=False, loop='adaptive', budget_mode='time')
            system = probe._system('planner'); content = json.dumps(payload, ensure_ascii=False, separators=(',',':'))
            body,_ = request_parts('chat_completions','mimo-v2.6-flash','','',system,content,8192,'default',
                output_limit_parameter='max_completion_tokens',base_url='https://opencode.ai/zen/go/v1',wire_policy='fast_json')
            assert canonical_wire_sha256(body) == request['wire_body_sha256'] == response['wire_body_sha256']
            assert hashlib.sha256(content.encode()).hexdigest() == request['payload_sha256']
            assert payload['observed_facts'] == make_observed_facts(payload)
            assert validate_evidence_claims(raw['candidates'][1], payload['observed_facts'], require=True)['passed']
            def replay(parsed, name):
                p = Planner(payload['task'], temp/name, time.monotonic()+1000, enabled=False, loop='adaptive', budget_mode='time')
                p._last_successful_request = {'call':4, 'request_sha256':request['request_sha256'],
                    'observed_facts_sha256':request_evidence_summary(payload)['observed_facts_sha256']}
                with patch.object(p, '_compact_payload', return_value=copy.deepcopy(payload)):
                    generator = p._propose_steps(profile, history, [parent], 1000, {'max_new_candidates':2})
                    next(generator)
                    try: generator.send(copy.deepcopy(parsed)); raise AssertionError('Unexpected follow-up role')
                    except StopIteration as done: result = done.value or []
                logs = [json.loads(line) for line in (p.work_dir/'llm_events.jsonl').read_text().splitlines()]
                assert not p._recent_proposal_rejections and p.calls == 0 and len(result) == 2
                return result, logs
            accepted, derived_events = replay(raw, 'actual_response')
            canonical = copy.deepcopy(raw)
            canonical['candidates'][1], operations = normalize_cleaning_wire_proposal(raw['candidates'][1])
            counterpart, canonical_events = replay(canonical, 'canonical_location_counterpart')
            project = lambda x: {k:x[k] for k in sorted(RECIPE_KEYS) if k in x}
            assert project(accepted[1]) == project(counterpart[1])
            assert effective_config(accepted[1], task_type='regression', metric='rmse') == effective_config(counterpart[1], task_type='regression', metric='rmse')
            assert accepted[1]['proposal_provenance']['raw_proposal_sha256'] == digest(original['candidates'][1])
            assert accepted[1]['proposal_provenance']['proposal_index'] == 1 and raw == original
            assert 'wire_canonicalization' not in counterpart[1]['proposal_provenance']
            write(OUT/'accepted_candidate.json', accepted[1]); write(OUT/'canonical_location_counterpart.json', counterpart[1])
            write(OUT/'raw_response_parsed.json', raw); write(OUT/'canonical_response_parsed.json', canonical)
            write(OUT/'accepted_all.json', accepted); write(OUT/'derived_planner_events.json', derived_events)
            summary = {'schema':'v41_rev10_captured_cleaning_replay_v1','status':'PASS',
                'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'candidate_sha256':EXPECTED,
                'source_sha256':inventory,'call':4,'proposal_index':1,'raw_candidates':2,'production_accepted':2,'production_rejected':0,
                'raw_provider_response_preserved':True,'raw_proposal_sha256':digest(original['candidates'][1]),
                'historical_native_wire_reconstructed_with_unchanged_system':True,'wire_body_sha256':request['wire_body_sha256'],
                'no_new_wire_call_claimed':True,'strict_current_production_parser_and_claims_passed':True,
                'canonical_recipe_identity_equal':True,'canonical_effective_config_equal':True,
                'canonical_counterpart_format':'full accepted candidate from separate offline canonical-location response',
                'wire_canonicalization':accepted[1]['proposal_provenance']['wire_canonicalization'],
                'existing_quality_source_split_repair_guards_unchanged':True,
                'full_run_qualification_assessed':False,'api_calls':0,'model_fits':0,'external_data_read':False,
                'derived_events_scope':'New offline Planner logs only; old live raw events remain immutable. No worker or successful training claim.',
                'evidence_files':[pin(ARCHIVE),pin(__file__),pin(WORK/'llm_events.jsonl'),pin(WORK/'trials.json'),pin(WORK/'profile.json'),
                    *[pin(OUT/name) for name in ('accepted_candidate.json','canonical_location_counterpart.json','raw_response_parsed.json','canonical_response_parsed.json','accepted_all.json','derived_planner_events.json')]]}
            write(OUT/'summary.json',summary)
            print(json.dumps({'status':'PASS','summary':pin(OUT/'summary.json'),'accepted_candidate':pin(OUT/'accepted_candidate.json')}))
if __name__ == '__main__': main()
