"""Independent read-only aggregate reconciliation; no provider/model execution."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import os
import statistics
import zipfile

BASE = Path(__file__).resolve().parent
EXPECTED_SUMMARY = '8a37ac9cc1f8dc763d99987b5a7a87c7e449907a1435ab0f4c98a34e525a35ee'
EXPECTED_ARCHIVE = 'ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d'
HOST = {'boot_id': '33efb4b9-4597-4cf8-b652-56cc149cdcc8', 'namespace': 'pid:[4026532218]'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())
def checked(record):
    path = Path(record['path']); assert sha(path) == record['sha256'], 'Changed evidence: ' + str(path)
    return path
def eq(a, b): assert math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13), (a, b)
def identity_key(row): return tuple(str(row[k]) for k in ['boot_id', 'namespace', 'pid', 'start_ticks'])


def main():
    root_path = BASE / 'functional_validation_001.json'
    assert sha(root_path) == EXPECTED_SUMMARY
    root = read(root_path)
    assert root['status'] == 'PASS_BOUNDED_FUNCTIONAL_NOT_FULL_RUN'
    assert root['candidate']['sha256'] == EXPECTED_ARCHIVE
    checked(root['candidate'])
    bound = {key: read(checked(rec)) for key, rec in root['stage_bindings'].items()}
    for rec in root['stage_evidence']: checked(rec)
    proposal, regfeedback, classfeedback = [bound[k] for k in ['initial_proposals', 'regression_feedback_raw', 'classification_feedback']]
    assert proposal['status'] == 'PASS' and regfeedback['status'] == 'FAIL'
    assert classfeedback['status'] == 'PASS_FEEDBACK_REPLY' and classfeedback['original_FAIL_modified'] is False
    assert proposal['actual_live_calls'] == 2 and regfeedback['actual_live_calls'] == classfeedback['actual_live_calls'] == 1
    refs = proposal['records'] + regfeedback['records'] + classfeedback['records']
    rows = [read(checked(p)) for p in refs]
    assert len(rows) == 4
    http, wrappers, event_evidence = [], [], []
    feedback_facts = {}
    for index, (ref, row) in enumerate(zip(refs, rows)):
        cell = checked(ref).parent
        assert row['actual_live_calls'] == row['sdk_delegate_invocations'] == 1
        assert row['production_request_outcome'] == 'ok' and row.get('error_type') is None
        assert row['raw_rejections'] == 0 and row['terminal_admission_failure'] is None
        assert row['sdk_retries'] == 0 and row['citations_bound'] is True
        events_path = cell / 'planner/llm_events.jsonl'
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        requests = [r for r in events if r['event'] == 'request']
        responses = [r for r in events if r['event'] == 'response']
        assert len(requests) == len(responses) == 1 and responses[0]['status'] == 'ok'
        assert not [e for e in events if e['event'] in ['proposal_rejected', 'terminal_admission_failure', 'terminal_request_failure']]
        http.append(responses[0]['elapsed_seconds']); wrappers.append(row['wall_seconds'])
        event_evidence.extend([pin(events_path), ref])
        if index >= 2:
            case = read(checked(row['case_context'])); payload = read(checked(row['payload']))
            fresh = read(checked(case['source']['fresh_numeric_feedback']))
            delivered = [r for r in payload['evidence'] if r.get('trial_id') == fresh['trial_id']]
            assert len(delivered) == 1
            assert delivered[0]['score'] == fresh['score'] and delivered[0]['utility'] == fresh['utility']
            gate = read(cell / 'pre_http_delivery_gate.json')
            assert gate['status'] == 'PASS' and gate['fresh_feedback_checked'] is True
            claims = [c for a in row['accepted'] for c in a.get('evidence_claims', [])]
            cited = any(c.get('fact_id') == fresh['trial_id'] + ':score' and c.get('value') == fresh['score'] for c in claims)
            feedback_facts[case['task']['task_type']] = {'fresh_score': fresh['score'], 'fresh_utility': fresh['utility'],
                'exactly_delivered': True, 'fresh_score_explicitly_cited': cited}
            if case['task']['task_type'] == 'regression':
                folds = delivered[0]['diagnostics']['validation_audit']['folds']
                assert folds == bound['training']['quality_diagnostics']['pairs'] and len(folds) == 2
                assert delivered[0]['diagnostics']['validation_audit']['all_window_nonworse'] is False
    assert rows[2]['passed'] is False and rows[2]['no_pending_duplicates'] is True and rows[2]['no_measured_duplicates'] is False
    assert rows[3]['passed'] is True and rows[3]['no_pending_duplicates'] is True and rows[3]['no_measured_duplicates'] is True
    assert sum(not r['no_measured_duplicates'] or not r['no_pending_duplicates'] for r in rows[2:]) == root['counts']['post_feedback_novelty_failures'] == 1
    assert root['counts']['actual_live_calls'] == 4 and root['counts']['proposal_calls'] == root['counts']['feedback_calls'] == 2
    assert root['counts']['transport_errors'] == root['counts']['semantic_rejections'] == root['counts']['provider_retries'] == 0
    assert http == root['timing']['HTTP_seconds_each'] and wrappers == root['timing']['wrapper_wall_seconds_each']
    eq(sum(http), root['timing']['HTTP_seconds_sum']); eq(statistics.median(http), root['timing']['HTTP_seconds_median'])
    eq(sum(wrappers), root['timing']['wrapper_wall_seconds_sum'])
    training = bound['training']; cases = training['cases']; tplan = bound['training_plan']
    assert training['status'] == 'PASS' and training['failure'] is None
    assert len(cases) == root['counts']['physical_training_operations'] == 6
    assert sum(c['full_refit_complete'] for c in cases) == root['counts']['full_refits'] == 2
    assert sum(c['reload_prediction_equal'] for c in cases) == root['counts']['exact_reloads'] == 6
    assert root['counts']['followup_recipes_trained'] == 0
    eq(training['wall_seconds'], root['timing']['fit_suite_wall_seconds'])
    for row, timed in zip(cases, root['timing']['per_case']):
        assert row['name'] == timed['name'] and row['refit'] is timed['refit']
        eq(row['wall_seconds'], timed['worker_wall_seconds']); eq(row['fit_seconds'], timed['fit_seconds'])
    assert root['quality']['temporal_windows'] == training['quality_diagnostics']['pairs']
    pairs = root['quality']['temporal_windows']
    assert pairs[0]['candidate_rmse'] > pairs[0]['historical_anchor_rmse']
    assert pairs[1]['candidate_rmse'] < pairs[1]['historical_anchor_rmse']
    assert root['quality']['all_window_nonworse'] is False and root['quality']['regression_recipe_promotable_under_temporal_guard'] is False
    for task, score_key, parent_key, delta_key in [
        ('regression', 'regression_primary_raw_RMSE', 'regression_saved_parent_primary_RMSE', 'regression_primary_difference_vs_saved_parent'),
        ('classification', 'classification_primary_macro_F1', 'classification_saved_parent_macro_F1', 'classification_difference_vs_saved_parent')]:
        primary = next(r for r in cases if r['name'] == task + '_primary')
        accepted = read(checked(tplan['accepted_candidates'][task]))
        record = next(r for r in rows[:2] if r['case'].startswith(task))
        context = read(checked(record['case_context']))
        parent = next(r for r in context['history'] if r['trial_id'] == accepted['parent_id'])
        eq(primary['score'], root['quality'][score_key]); eq(parent['score'], root['quality'][parent_key])
        eq(primary['score'] - parent['score'], root['quality'][delta_key])
    assert root['quality']['requested_targets'] == {'raw_RMSE': .3, 'macro_F1': .68}
    assert root['quality']['requested_targets_established'] is False and root['quality']['outer_targets_assessed'] is False
    assert root['quality']['new_confirmation_scores'] is False and root['quality']['selection_guards_modified'] is False
    assert feedback_facts['regression']['fresh_score_explicitly_cited'] is True
    assert feedback_facts['classification']['fresh_score_explicitly_cited'] is False
    for key in ['both_tasks_exact_fresh_score_and_utility_delivered', 'both_temporal_window_diagnostics_delivered_to_regression', 'regression_raw_novelty_FAIL_preserved']:
        assert root['feedback'][key] is True
    assert root['feedback']['classification_fresh_score_explicitly_cited'] is False and root['feedback']['complete_causal_understanding_proven'] is False
    assert bound['regression_feedback_review']['fresh_score_and_cleaning_count_explicitly_cited'] is True
    assert bound['classification_review']['new_followup_change'] == [{'path': 'class_weight_power', 'before': .5, 'after': .8}]
    retired_path = BASE / 'root_bounded_process_retirement_001.json'
    retired = read(retired_path); assert retired['status'] == 'PASS' and retired['remaining'] == []
    assert retired['identity_count'] == len(retired['identities']) == root['counts']['retired_registered_identities'] == 12
    reconstruct = []
    for rec in retired['source_registrations']:
        registration = read(checked(rec))
        reconstruct.extend(registration['identities'] if 'identities' in registration else [registration['actor']])
    assert {identity_key(x) for x in reconstruct} == {identity_key(x) for x in retired['identities']}
    assert len({identity_key(x) for x in reconstruct}) == 12
    current_host = {'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'namespace': os.readlink('/proc/self/ns/pid')}
    assert current_host == HOST == retired['host']
    process_reviews = []
    for expected in retired['identities']:
        observation = None
        try:
            raw = Path('/proc', str(expected['pid']), 'stat').read_text(); parts = raw[raw.rfind(')') + 2:].split()
            observation = {'pid': expected['pid'], 'start_ticks': parts[19], 'namespace': os.readlink(f"/proc/{expected['pid']}/ns/pid"), 'boot_id': current_host['boot_id']}
        except (FileNotFoundError, ProcessLookupError): pass
        present = observation is not None and identity_key(observation) == identity_key(expected)
        assert not present
        process_reviews.append({'registered': expected, 'observation': observation, 'same_identity_present': False})
    oldplan = read(BASE / 'bounded_call_plan_001.json')
    with zipfile.ZipFile(checked(root['candidate'])) as now, zipfile.ZipFile(checked(oldplan['parent_archive'])) as prior:
        assert len(now.namelist()) == 58 and set(now.namelist()) == set(prior.namelist())
        changed = [n for n in sorted(now.namelist()) if now.read(n) != prior.read(n)]
    assert changed == root['source_change']['changed_modules'] == ['frankenml_llm.py']
    assert root['source_change']['unchanged_modules'] == 57
    assert root['new_full_wave_authorized'] is False and root['full_three_hour_quality_validated'] is False
    assert root['outer_data_read'] is False and root['clock_extended'] is False
    assert datetime.datetime.fromisoformat(root['fixed_existing_deadline_utc']) == datetime.datetime.fromisoformat(oldplan['fixed_deadline_utc'])
    report = {'schema': 'v41_rev16_independent_root_summary_review_v1', 'status': 'PASS',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'root_summary': pin(root_path),
        'review_script': pin(__file__), 'candidate_sha256': EXPECTED_ARCHIVE, 'blockers': [],
        'counts_reconciled': root['counts'], 'timing_recomputed_from_native_response_and_fit_receipts': root['timing'],
        'quality_reconciled_to_physical_cases_and_saved_parents': root['quality'], 'fresh_feedback': feedback_facts,
        'original_novelty_FAIL_preserved': True, 'full_causal_feedback_understanding_not_established': True,
        'retirement': pin(retired_path), 'identities_rechecked': process_reviews,
        'api_calls': 0, 'fits': 0, 'model_loads': 0, 'constructors': 0, 'outer_data_read': False,
        'frozen_receipts_modified': False, 'new_full_wave_authorized': False,
        'evidence_files': [*root['stage_evidence'], *event_evidence],
        'scope': 'Read-only independent aggregate reconciliation. Bounded functional chains pass; first temporal window and class parent comparison do not show quality promotion. Fresh class facts were delivered but not cited; full causal interpretation is not established. No full three-hour run or outer assessment has occurred.'}
    target = BASE / 'independent_root_summary_review_001.json'
    with target.open('x') as stream: json.dump(report, stream, indent=2, ensure_ascii=False); stream.write('\n')
    print(json.dumps(pin(target)))


if __name__ == '__main__': main()
