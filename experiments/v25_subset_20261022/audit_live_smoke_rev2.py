"""Read-only technical audit of completed exact-ZIP synthetic smoke attempts."""
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

EXPECTED = '014cc23f80b512a08aac0c7abea0a5bb707664768ef9624601307cd71b5c4b16'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(directory):
    root = Path(directory).resolve()
    if not (root / 'launch_receipt.json').is_file():
        raise ValueError('Natural completion receipt is required')
    output = root / 'live_audit.json'
    if output.exists():
        raise FileExistsError(output)
    hashes = {}

    def read(path, default=None):
        path = Path(path)
        if not path.exists():
            return default
        hashes[str(path.relative_to(root))] = sha(path)
        return json.loads(path.read_text())

    def lines(path):
        path = Path(path)
        if not path.exists():
            return []
        hashes[str(path.relative_to(root))] = sha(path)
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    launch = read(root / 'launch_receipt.json')
    freeze = read(root / 'source_freeze.json')
    plan = read(root / 'run_plan.json')
    started = read(root / 'attempt_started.json')
    report = read(root / 'frankenml_report.json', {})
    runtime = read(root / 'frankenml_runtime.json', {})
    run = Path(report.get('run_directory', root / 'missing_run')).resolve()
    assert run.is_relative_to(root), 'Unexpected run directory'
    trials = read(run / 'trials.json', [])
    refits = read(run / 'refits.json', [])
    research = read(run / 'research_results.json', [])
    screen = read(run / 'screening_results.json', [])
    screen_fits = read(run / 'screen_trials.json', [])
    events = lines(run / 'events.jsonl')
    llm_events = lines(run / 'llm_events.jsonl')
    archive = Path(freeze['archive_path'])
    source_checks = {
        'archive_sha_exact': sha(archive) == EXPECTED == freeze['archive_sha256'] == launch['archive_sha256'],
        'launch_freeze_identity': started['source_freeze_sha256'] == launch['source_freeze_sha256'] == sha(root / 'source_freeze.json'),
        'plan_unchanged': sha(root / 'run_plan.json') == freeze['plan_sha256'],
        'launcher_unchanged': sha(root / 'launch_smoke.py') == freeze['launcher_sha256'],
        'input_hashes_match_plan_and_freeze': plan['input_sha256'] == freeze['input_sha256'] == launch['input_sha256_after'],
        'all_inputs_unchanged': all(sha(root / name) == expected for name, expected in freeze['input_sha256'].items()),
        'runtime_hashes_match_receipt': freeze['source_files'] == launch['runtime_source_sha256_after'],
        'runtime_files_unchanged': all(sha(root / 'runtime' / name) == expected for name, expected in freeze['source_files'].items())}
    with zipfile.ZipFile(archive) as z:
        source_checks['runtime_bytes_equal_exact_zip'] = (set(z.namelist()) == set(freeze['source_files'])
            and all(z.read(name) == (root / 'runtime' / name).read_bytes() for name in z.namelist()))
    # Compile only the archived pure ancestry helper. No agent imports/models.
    tree = ast.parse((root / 'runtime/frankenml_search.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'recipe_lineage')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'archived_recipe_lineage', 'exec'), namespace)
    lineage = namespace['recipe_lineage']
    indexed = {row['trial_id']: row for row in trials}
    members = (report.get('selection') or {}).get('members', [])
    selected = [{'trial_id': row['trial_id'], 'weight': row.get('weight'),
        'record_found': row['trial_id'] in indexed,
        'lineage': lineage(indexed[row['trial_id']], trials) if row['trial_id'] in indexed else None,
        'has_generated_code': bool(row.get('candidate', {}).get('feature_code'))} for row in members]
    provenance = report.get('submission_provenance') or {}
    published_evidence = []
    for member in provenance.get('members', []):
        full = member.get('full_data_refit') is True
        fit_id = ('refit_' if full else '') + member['trial_id']
        evidence_path = run / ('refits' if full else 'trials') / fit_id / 'evidence.json'
        fit = read(evidence_path, {})
        published_evidence.append({'trial_id': member['trial_id'], 'fit_trial_id': fit_id,
            'full_data_refit': full, 'weight': member.get('weight'),
            'hash_verified': evidence_path.exists() and sha(evidence_path) == member.get('fit_evidence_sha256'),
            'training_verified': fit.get('trial_id') == fit_id and fit.get('status') == 'ok'
                and fit.get('training_completed') is True
                and (fit.get('split_hash') == 'full_training') == full,
            'lineage': lineage(indexed[member['trial_id']], trials) if member['trial_id'] in indexed else None})
    target = report.get('target', 'target')
    with (root / 'sample_submission.csv').open() as f:
        reader = csv.DictReader(f); sample_columns = reader.fieldnames; sample = list(reader)
    with (root / 'test.csv').open() as f:
        reader = csv.DictReader(f); test_columns = reader.fieldnames; test = list(reader)
    with (root / 'submission.csv').open() as f:
        reader = csv.DictReader(f); submission_columns = reader.fieldnames; submission = list(reader)
    ids = [column for column in sample_columns if column != target]
    values = [float(row[target]) for row in submission]
    finite = all(math.isfinite(x) for x in values)
    valid_classes = set()
    profile = read(run / 'profile.json', {})
    # Finite label output is checked here; the engine attests its complete
    # declared class/schema contract. No training target column is read.
    csv_checks = {'schema': submission_columns == sample_columns,
        'row_count': len(submission) == len(sample) == len(test),
        'finite': finite, 'test_contains_no_target': target not in test_columns,
        'csv_sha_matches_provenance': sha(root / 'submission.csv') == provenance.get('csv_sha256') == launch.get('submission_sha256'),
        'engine_submission_verified': runtime.get('submission_verified') is True,
        'full_refit_complete': provenance.get('full_refit_complete') is True}
    csv_checks['published_composition_evidence_verified'] = (bool(published_evidence)
        and all(row['full_data_refit'] and row['hash_verified'] and row['training_verified'] for row in published_evidence)
        and abs(sum(row['weight'] for row in published_evidence) - 1.) < 1e-7
        and [row['trial_id'] for row in published_evidence] ==
            (runtime.get('submission_provenance') or {}).get('selected_trial_ids'))
    if ids:
        csv_checks['identifier_order'] = all([[r[c] for c in ids] for r in submission] ==
                                           [[r[c] for c in ids] for r in sample] for _ in [0])
    row_order_scope = ('Exact declared identifiers checked' if ids else
        'Output has no identifier column; row count/schema and engine order attestation checked, semantic ordering cannot be independently inferred from values')
    requests = [row for row in llm_events if row['event'] == 'request']
    contexts = {row['call']: row for row in llm_events if row['event'] == 'request_context'}
    responses = [row for row in llm_events if row['event'] == 'response']
    response_by_call = {row['call']: row for row in responses}
    config = next((row for row in llm_events if row['event'] == 'configuration'), {})
    # Reconstruct each public system/payload from exact archived code. Disabled
    # Planner + cleared ENV + mocked transport cannot make an API request.
    sys.path.insert(0, str(root / 'runtime'))
    import frankenml_llm as m
    from frankenml_context_budget import ContextBudget
    request_audits = []
    with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            'FRANKEN_LLM_TOOLKIT': '1' if config.get('toolkit_enabled') else '0'}, clear=True), \
            patch.object(m, '_http_request', side_effect=AssertionError('Audit transport forbidden')):
        for request in requests:
            context = contexts.get(request['call'])
            checks = {'context_present': context is not None}
            measured = request.get('context_budget') or {}
            content = json.dumps(context['payload'], ensure_ascii=False) if context else ''
            checks['payload_hash'] = bool(context and hashlib.sha256(content.encode()).hexdigest() ==
                                          request.get('payload_sha256') == context.get('payload_sha256'))
            message = content
            if request.get('retry', 0):
                prior = response_by_call.get(request['call'] - 1, {})
                message += '\nThe previous response was rejected: ' + str(prior.get('error', ''))[:500]
            checks['message_hash'] = hashlib.sha256(message.encode()).hexdigest() == request.get('message_sha256')
            planner = m.Planner(context['payload'].get('task', {}) if context else {},
                Path(d) / str(request['call']), time.monotonic() + 30, enabled=False,
                loop=config.get('loop', 'adaptive'), features_enabled=config.get('features_enabled', True),
                api_format=config.get('api_format', 'chat_completions'))
            system = planner._system(request['purpose'])
            repeated = ContextBudget.from_env().assess(system, message)
            keys = ['window_tokens', 'system_tokens', 'content_tokens', 'input_tokens',
                    'reserved_response_tokens', 'total_budgeted_tokens', 'token_count_method']
            checks['offline_context_recount'] = all(measured.get(key) == repeated[key] for key in keys)
            checks['budget_defaults_and_fits'] = (measured.get('window_tokens') == 65536
                and measured.get('reserved_response_tokens') == 8192
                and measured.get('fits') is True and measured.get('total_budgeted_tokens', 65537) <= 65536)
            body = {'model': request.get('model_requested'), 'messages': [
                {'role': 'system', 'content': system}, {'role': 'user', 'content': message}]}
            checks['exact_request_hash_reconstructed'] = hashlib.sha256(
                json.dumps(body, ensure_ascii=False).encode()).hexdigest() == request.get('request_sha256')
            request_audits.append({'call': request['call'], 'purpose': request['purpose'],
                'retry': request.get('retry'), 'checks': checks,
                'context_tokens': {key: measured.get(key) for key in keys},
                'delivered_research_ids': [r.get('trial_id') for r in (context or {}).get('payload', {}).get('research_results', [])],
                'delivered_fact_ids': [r.get('fact_id') for r in (context or {}).get('payload', {}).get('observed_facts', [])],
                'observed_provider_prompt_tokens': (response_by_call.get(request['call'], {}).get('usage') or {}).get('prompt_tokens')})
    usage = report.get('llm_usage') or {}
    activity = report.get('llm_activity') or {}
    harness = report.get('harness') or {}
    reservations = [row for row in events if row['event'] == 'harness_cycle_reservation']
    accepted = [r for r in reservations if r.get('accepted') is True]
    rejected = [r for r in reservations if r.get('accepted') is False]
    llm_trials = [row for row in trials if row.get('origin', row.get('candidate', {}).get('origin')) == 'llm']
    trained = [row for row in llm_trials if row.get('training_completed')]
    successful_responses = [row for row in responses if row.get('status') == 'ok']
    ordinary_successful = [row for row in successful_responses if row.get('purpose') != 'review']
    if trained and harness.get('feedback_completed', 0) and report.get('secondary_fit_budget', {}).get('actual', 0) >= 4:
        classification = 'trained_checked_feedback_cycle'
    elif trained:
        classification = 'llm_training_partial_cycle'
    elif ordinary_successful:
        classification = 'planning_response_without_llm_training'
    elif successful_responses:
        classification = 'successful_final_review_only'
    elif requests:
        classification = 'review_attempt_only_no_valid_response' if all(r['purpose'] == 'review' for r in requests) else 'llm_attempt_without_valid_response'
    else:
        classification = 'no_llm_request'
    guard = (report.get('selection') or {}).get('selection_guard') or {}
    decision = guard.get('decision') or {}
    starts = [row for row in events if row['event'] == 'harness_execution_started']
    finishes = [row for row in events if row['event'] == 'harness_execution_finished']
    balance = sorted(r['identifier'] for r in starts) == sorted(r['identifier'] for r in finishes)
    technical_checks = {**source_checks, **csv_checks,
        'launcher_pass': launch.get('passed_runtime') is True,
        'request_accounting': len(requests) == usage.get('calls', 0),
        'all_delivered_requests_pass_context_audit': all(all(r['checks'].values()) for r in request_audits),
        'balanced_execution_intervals': balance,
        'no_active_intervals_at_finish': not (harness.get('concurrency') or {}).get('active', []),
        'selected_members_all_resolve_to_primary_records': all(row['record_found'] for row in selected),
        'no_subset_predictions_selected': all(row['trial_id'] not in {r['trial_id'] for r in screen_fits} for row in selected)}
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Independent technical audit of completed synthetic run; no outer labels or quality scoring',
        'archive_sha256': EXPECTED, 'directory': str(root), 'completed': True,
        'source_and_input_integrity': source_checks, 'csv_checks': csv_checks,
        'row_order_verification_scope': row_order_scope,
        'runtime': {key: launch.get(key) for key in ['returncode', 'wall_seconds', 'launcher_stop_reason', 'peak_launcher_tree_rss_mb', 'passed_runtime']},
        'budgets': {'declared': plan['environment'], 'time': report.get('time_budget'),
                    'context': usage.get('context_budget')},
        'activity_classification': classification,
        'llm': {key: usage.get(key) for key in ['calls', 'http_successful_calls', 'successful_calls', 'calls_by_purpose',
            'proposals_accepted', 'feature_codes_accepted', 'feature_codes_rejected', 'repairs_accepted',
            'schema_errors', 'truncated_responses', 'requested_model', 'response_models_observed',
            'prompt_tokens_observed', 'completion_tokens_observed', 'wall_seconds', 'calls_without_complete_usage']},
        'responses': [{key: row.get(key) for key in ['call', 'purpose', 'status', 'http_status', 'exception_type',
            'elapsed_seconds', 'usage_complete', 'stop_reason', 'response_model']} for row in responses],
        'transport_cancellations': [{key: row.get(key) for key in ['operation_id', 'reason']}
            for row in llm_events if row['event'] == 'async_cancelled'],
        'proposal_evidence': [{'event': row['event'], 'candidates': [
            {'family': c.get('family'), 'parent_id': c.get('parent_id'),
             'has_feature_request': bool(c.get('feature_request')), 'has_feature_code': bool(c.get('feature_code')),
             'evidence_audit_passed': (c.get('evidence_audit') or {}).get('passed'),
             'request_call': (c.get('evidence_audit') or {}).get('call')}
            for c in (row.get('accepted', []) if row['event'] == 'proposals' else [row.get('candidate')]) if isinstance(c, dict)]}
            for row in llm_events if row['event'] in {'proposals', 'feature_hypothesis', 'feature_code'}],
        'proposal_rejections': [{key: row.get(key) for key in ['reason', 'trial_id', 'parent_id']}
            for row in events if row['event'] == 'harness_proposal_rejected'],
        'request_context_audits': request_audits,
        'model_activity': {'primary_attempted': len(trials), 'primary_successful': sum(r.get('status') == 'ok' for r in trials),
            'llm_origin_attempted': len(llm_trials), 'llm_origin_training_completed': len(trained),
            'llm_origin_feature_applied': sum(bool(r.get('feature_applied')) for r in trained),
            'secondary_fit_budget': report.get('secondary_fit_budget'),
            'screening_physical_fits': len(screen_fits), 'screening_hypotheses': len(screen),
            'refits_attempted': report.get('refits_attempted'), 'refits_successful': report.get('refits_successful'),
            'failed_primary': [{key: r.get(key) for key in ['trial_id', 'status', 'origin', 'training_started', 'training_completed']}
                               for r in trials if r.get('status') != 'ok']},
        'cycles': {'accepted_reservations': len(accepted), 'rejected_reservations': len(rejected),
            'first_rejection': ({key: rejected[0].get(key) for key in ['elapsed_seconds', 'reason', 'insufficient',
                'required', 'available_after_existing_holds_and_final_reserves']} if rejected else None),
            'feedback_completed': harness.get('feedback_completed'), 'feedback_failed': harness.get('feedback_failed'),
            'stop_reason': harness.get('stop_reason'), 'stop_details': harness.get('stop_details'),
            'search_closed': harness.get('search_closed'), 'transport_drained': harness.get('transport_drained'),
            'execution_intervals_balanced': balance},
        'final_review': {key: (usage.get('final_review') or {}).get(key) for key in ['status', 'visible_ids_valid',
            'required_recent_evidence_covered', 'selection_changed']},
        'selection': {'members': selected, 'published_members': published_evidence,
            'guard_kind': guard.get('kind'), 'guard_decision': {key: decision.get(key) for key in ['accepted', 'reason']},
            'confirmation_used_for_search': guard.get('confirmation_used_for_search'),
            'generated_code_policy': guard.get('generated_code_policy'),
            'excluded_llm_candidates': guard.get('excluded_llm_candidates'),
            'full_refit_complete': provenance.get('full_refit_complete')},
        'technical_checks': technical_checks, 'passed_technical': all(technical_checks.values()),
        'quality_improvement_established': False, 'api_calls_by_auditor': 0,
        'limitations': ['Synthetic technical test, not a comparison of predictive quality.',
            'Qwen-reference context counts do not claim exact MiMo tokenizer or hosting-template equivalence.',
            '8192 response tokens are an admission reserve, not a server generation cap.',
            'Dependency versions were recorded by launcher; installed package contents were not completely sealed.'],
        'evidence_sha256': hashes, 'audit_script_sha256': sha(__file__)}
    with output.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'output': str(output), 'passed_technical': result['passed_technical'],
        'activity_classification': classification, 'calls': usage.get('calls'),
        'parsed': usage.get('successful_calls'), 'llm_trained': len(trained),
        'feedback': harness.get('feedback_completed'), 'failed_checks': [k for k,v in technical_checks.items() if not v]}))


if __name__ == '__main__':
    audit(sys.argv[1])
