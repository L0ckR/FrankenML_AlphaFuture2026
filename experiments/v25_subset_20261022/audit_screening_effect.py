#!/usr/bin/env python3
"""Post-barrier V25 behavior audit. JSON/JSONL only; no scorer or agent imports.

This program never opens evaluator arrays, predictions, data tables or models.
It refuses to inspect reports/trials until all eight planned receipts and the
published comparison/evaluation marker agree. Run once into a new output file.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def total(rows, key):
    return math.fsum(row[key] for row in rows if isinstance(row, dict) and number(row.get(key)))


def picked(value, keys):
    return {key: value[key] for key in keys if key in value} if isinstance(value, dict) else {}


class Reader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}

    def read(self, path, *, optional=False, default=None):
        path = Path(path).resolve()
        require(path.is_relative_to(self.root), 'Evidence path outside the study root')
        require(path.suffix in {'.json', '.jsonl'}, 'Only JSON/JSONL evidence may be opened')
        if not path.exists() and optional:
            return default
        require(path.is_file(), 'Required evidence missing: ' + str(path.relative_to(self.root)))
        raw = path.read_bytes()
        self.hashes[str(path.relative_to(self.root))] = hashlib.sha256(raw).hexdigest()
        try:
            if path.suffix == '.jsonl':
                return [json.loads(line) for line in raw.splitlines() if line.strip()]
            return json.loads(raw)
        except (ValueError, UnicodeError) as error:
            raise AuditError('Malformed completed JSON evidence: ' + str(path.relative_to(self.root))) from error


def barrier(reader):
    """No score-bearing file is opened before the eight-completion check."""
    root = reader.root
    plan = reader.read(root/'comparison_plan.json')
    schedule = plan.get('schedule', [])
    require(plan.get('attempt_count') == 8 and len(schedule) == 8, 'Expected exactly eight scheduled attempts')
    jobs = {}
    for job in schedule:
        require(isinstance(job, dict), 'Malformed scheduled job')
        arm, case = job.get('arm'), job.get('case')
        require(all(isinstance(v, str) and re.fullmatch(r'[a-zA-Z0-9_]+', v) for v in (arm, case)),
                'Invalid arm/case path components')
        key = arm+'/'+case
        require(key not in jobs, 'Duplicate scheduled attempt')
        jobs[key] = job
    require(len({job['case'] for job in jobs.values()}) == 4, 'Expected four cases')
    require(len({job['arm'] for job in jobs.values()}) == 2, 'Expected two release arms')
    paths = {key: root/'runs'/key/'harness_receipt.json' for key in jobs}
    require(all(path.is_file() for path in paths.values()), 'All eight receipts must exist before audit')
    require(set(root.glob('runs/*/*/harness_receipt.json')) == set(paths.values()),
            'Unexpected completed attempt outside the eight-job schedule')
    plan_sha = reader.hashes['comparison_plan.json']
    receipts = {}
    for key, path in paths.items():
        receipt = reader.read(path)
        require(isinstance(receipt, dict) and receipt.get('completed') is True, 'Incomplete receipt: '+key)
        require(receipt.get('job') == jobs[key], 'Receipt job differs from schedule: '+key)
        require(receipt.get('plan_sha256') == plan_sha, 'Receipt plan mismatch: '+key)
        receipts[key] = receipt
    # Both files are read only after every receipt was proved complete.
    marker = reader.read(root/'evaluation_started.json')
    require(marker.get('plan_sha256') == plan_sha and marker.get('all_eight_attempts_completed_before_labels') is True,
            'Unverified evaluation barrier')
    for key, path in paths.items():
        require(marker.get('receipt_sha256', {}).get(key) == reader.hashes[str(path.relative_to(root))],
                'Evaluation receipt hash mismatch: '+key)
    comparison = reader.read(root/'comparison.json')
    require(comparison.get('plan_sha256') == plan_sha and comparison.get('attempt_count') == 8
            and comparison.get('all_eight_attempts_completed_before_labels') is True, 'Unverified published comparison')
    rows = comparison.get('cases', [])
    require(isinstance(rows, list) and len(rows) == 4, 'Comparison cases missing')
    compared = {}
    for row in rows:
        for arm, result in row.get('arms', {}).items():
            key = arm+'/'+str(row.get('case'))
            require(key in jobs and key not in compared, 'Comparison attempt mismatch')
            require(result.get('receipt_sha256') == reader.hashes[str(paths[key].relative_to(root))],
                    'Comparison receipt hash mismatch: '+key)
            compared[key] = result
    require(set(compared) == set(jobs), 'Comparison does not cover all eight attempts')
    return plan, jobs, receipts, comparison, compared


def lineage(identifier, indexed):
    """Iterative exact saved ancestry; no reconstruction of missing parents."""
    todo, seen, origins, code_ids, unresolved = [identifier], set(), set(), set(), set()
    while todo:
        key = todo.pop()
        if not isinstance(key, str):
            unresolved.add('invalid_reference')
            continue
        if key in seen:
            continue
        seen.add(key)
        row = indexed.get(key)
        if not isinstance(row, dict):
            unresolved.add(key)
            continue
        recipe = row.get('candidate') or {}
        origins.add(row.get('origin', recipe.get('origin', 'unknown')))
        if row.get('feature_code_sha256') or recipe.get('feature_code') or recipe.get('feature_code_sha256'):
            code_ids.add(key)
        refs = recipe.get('reference_ids', [])
        if isinstance(refs, list):
            todo.extend(refs)
        else:
            unresolved.add('invalid_reference_ids')
        if recipe.get('parent_id') is not None:
            todo.append(recipe['parent_id'])
    return {'contains_llm_origin': 'llm' in origins, 'contains_generated_code': bool(code_ids),
            'ancestor_ids': sorted(seen), 'code_trial_ids': sorted(code_ids),
            'unresolved_ids': sorted(unresolved), 'causal_contribution_established': False}


def llm_delivery(events, screen_ids):
    contexts, delivered, claims, payload_errors = {}, {}, [], []
    latest_call = None
    event_counts = Counter()
    reviews = []
    for position, row in enumerate(events):
        if not isinstance(row, dict):
            continue
        event_counts[row.get('event', 'missing')] += 1
        if row.get('event') == 'request_context':
            call, payload = row.get('call'), row.get('payload')
            if not isinstance(call, int) or not isinstance(payload, dict):
                continue
            latest_call = call
            actual_sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
            valid_hash = actual_sha == row.get('payload_sha256')
            if not valid_hash:
                payload_errors.append(call)
            facts = {fact.get('fact_id'): fact.get('value') for fact in payload.get('observed_facts', [])
                     if isinstance(fact, dict) and isinstance(fact.get('fact_id'), str)}
            contexts[call] = {'facts': facts, 'position': position, 'hash_valid': valid_hash}
            for item in payload.get('research_results', []):
                if not isinstance(item, dict) or item.get('trial_id') not in screen_ids:
                    continue
                identifier = item['trial_id']
                delivered.setdefault(identifier, []).append({'call': call, 'purpose': row.get('purpose'),
                    'payload_sha256': row.get('payload_sha256'), 'payload_hash_valid': valid_hash,
                    'screening_object_present': isinstance(item.get('screening'), dict),
                    'visible_fact_ids': sorted(key for key in facts if key.startswith(identifier+':'))})
        if row.get('event') == 'proposals':
            for candidate in row.get('accepted', []):
                if not isinstance(candidate, dict):
                    continue
                audit = candidate.get('evidence_audit') or {}
                call = audit.get('call')
                # No inference from descendant trial evidence_audit.call.
                context = contexts.get(call)
                if context is None or context['position'] >= position:
                    continue
                for claim in candidate.get('evidence_claims', []):
                    if not isinstance(claim, dict) or not isinstance(claim.get('fact_id'), str):
                        continue
                    fact_id = claim['fact_id']
                    if fact_id.split(':', 1)[0] not in screen_ids:
                        continue
                    expected = context['facts'].get(fact_id)
                    actual = claim.get('value')
                    same_type = isinstance(actual, bool) == isinstance(expected, bool)
                    claims.append({'call': call, 'screen_id': fact_id.split(':', 1)[0], 'fact_id': fact_id,
                        'delivered_typed_value_matches': fact_id in context['facts'] and same_type and actual == expected,
                        'request_hash_valid': context['hash_valid'],
                        'accepted_proposal_parent_id': candidate.get('parent_id'),
                        'source': 'accepted_proposal_fresh_evidence_audit_call', 'reasoning_correctness_proved': False})
        if row.get('event') == 'final_review':
            audit = row.get('evidence_audit') or {}
            screen_claims = [picked(check, ('fact_id', 'passed')) for check in audit.get('checks', [])
                if isinstance(check, dict) and isinstance(check.get('fact_id'), str)
                and check['fact_id'].split(':', 1)[0] in screen_ids]
            reviews.append({'status': row.get('status'), 'call': audit.get('call', latest_call),
                'required_recent_evidence_covered': row.get('required_recent_evidence_covered'),
                'visible_ids_valid': row.get('visible_ids_valid'), 'screening_claims': screen_claims})
    return {'request_context_count': len(contexts), 'request_payload_hash_errors': payload_errors,
            'screening_delivery': delivered, 'accepted_proposal_screening_citations': claims,
            'final_reviews': reviews, 'event_counts': dict(event_counts),
            'delivery_or_valid_citation_is_not_proof_of_sound_reasoning': True}


def audit_run(reader, key, receipt, comparison):
    directory = reader.root/'runs'/key
    result = {'job': key, 'technical_pass': receipt.get('passed'),
        'failed_checks': sorted(k for k, v in (receipt.get('checks') or {}).items() if v is not True),
        'failure_retained': receipt.get('failure_retained'),
        'wall_seconds_including_audit': receipt.get('wall_seconds_including_audit'),
        'resource_usage': picked(receipt.get('resource_usage'), ('returncode', 'deadline_exceeded',
            'memory_exceeded', 'peak_rss_mb', 'elapsed_seconds', 'samples')),
        'outer_quality_from_existing_comparison_only': picked(comparison, ('passed', 'outer_metrics'))}
    report = reader.read(directory/'task/frankenml_report.json', optional=True)
    if not isinstance(report, dict):
        result.update(available=False, reason='completed_attempt_has_no_report')
        return result
    task_root = (directory/'task').resolve()
    work = Path(report.get('run_directory', '')).resolve()
    require(work.is_relative_to(task_root) and work != task_root, 'Reported work path outside owned attempt')
    trials = reader.read(work/'trials.json', optional=True, default=[])
    fits = reader.read(work/'screen_trials.json', optional=True, default=[])
    screens = reader.read(work/'screening_results.json', optional=True, default=[])
    screen_plan = reader.read(work/'screening_plan.json', optional=True)
    research = reader.read(work/'research_results.json', optional=True, default=[])
    llm_events = reader.read(work/'llm_events.jsonl', optional=True, default=[])
    engine_events = reader.read(work/'events.jsonl', optional=True, default=[])
    refits = reader.read(work/'refits.json', optional=True, default=[])
    primary = {row['trial_id']: row for row in trials if isinstance(row, dict) and isinstance(row.get('trial_id'), str)}
    indexed_fits = {row['trial_id']: row for row in fits if isinstance(row, dict) and isinstance(row.get('trial_id'), str)}
    screen_ids = {row['trial_id'] for row in screens if isinstance(row, dict) and isinstance(row.get('trial_id'), str)}
    issues = []
    if len(indexed_fits) != len(fits):
        issues.append('invalid_or_duplicate_physical_screen_fit_ids')
    if set(indexed_fits) & set(primary):
        issues.append('screen_fit_id_in_primary_records')
    for row in fits:
        if row.get('purpose') != 'hypothesis_screening' or row.get('publication_authorized') is not False:
            issues.append('screen_fit_wrong_purpose_or_publication_flag')
    selection = report.get('selection') or {}
    members = selection.get('members') or []
    published = (report.get('submission_provenance') or {}).get('members') or []
    selected_ids = {member.get('trial_id') for member in members+published}
    if selected_ids & set(indexed_fits):
        issues.append('screen_fit_selected_or_published')
    rows, cached_uses, paired_rungs = [], 0, 0
    for screen in screens:
        identity = screen['trial_id']
        observations = screen.get('observations') or []
        linked_fits = [fit for fit in fits if fit['trial_id'].startswith(identity+'_')]
        if screen.get('physical_fit_attempts') != len(linked_fits):
            issues.append(identity+':physical_fit_count_mismatch')
        compact_observations = []
        for observation in observations:
            cached_uses += int(observation.get('baseline_cached') is True)
            paired_rungs += 1
            linked = {}
            for role in ('baseline', 'candidate'):
                fit_id = observation.get(role+'_fit_id')
                fit = indexed_fits.get(fit_id)
                supplied = observation.get(role+'_identity') or {}
                valid = bool(fit) and digest(fit.get('effective_config')) == supplied.get('recipe_sha256')
                if not valid:
                    issues.append(identity+':'+role+'_recipe_or_fit_link_invalid')
                linked[role] = {'fit_id': fit_id, 'physical_fit_exists': bool(fit), 'recipe_identity_matches': valid}
            compact_observations.append({**picked(observation, ('rung_id', 'train_rows', 'full_fidelity', 'baseline_cached')),
                'links': linked, 'evidence': picked(observation.get('evidence'), ('available', 'uncertain', 'reason',
                    'baseline_score', 'candidate_score', 'utility_gain', 'lower_gain', 'upper_gain', 'valid_draws',
                    'invalid_draws', 'validation_units', 'metric_prediction_cells', 'deadline_mode', 'scope'))})
        full_id = screen.get('full_trial_id')
        full_record = primary.get(full_id)
        if full_id and (not full_record or full_record.get('purpose', 'primary_search') != 'primary_search'):
            issues.append(identity+':full_promotion_link_not_primary')
        if screen.get('action') == 'stop_screening' and full_id:
            issues.append(identity+':screened_out_record_has_direct_full_link')
        fit_wall = total(linked_fits, 'elapsed_seconds')
        elapsed = screen.get('elapsed_seconds')
        overhead = elapsed-fit_wall if number(elapsed) else None
        rows.append({**picked(screen, ('trial_id', 'status', 'reason', 'action', 'candidate_sha256', 'candidate_family',
                'baseline_trial_id', 'elapsed_seconds', 'physical_fit_attempts', 'budget_seconds', 'per_fit_seconds',
                'protected_full_cycle_seconds', 'full_trial_id', 'full_training_status', 'full_training_completed',
                'full_training_rows', 'publication_authorized', 'full_promotion_required')),
            'physical_fit_wall_seconds': fit_wall, 'non_fit_overhead_estimate_seconds': overhead,
            'paired_rungs': compact_observations,
            'selected_full_descendants': [member.get('trial_id') for member in members
                if full_id and full_id in lineage(member.get('trial_id'), primary)['ancestor_ids']],
            'full_link_status_matches': None if not full_id else bool(full_record)
                and full_record.get('status') == screen.get('full_training_status')})
    delivery = llm_delivery(llm_events, screen_ids)
    issues.extend('payload_hash_mismatch_call_'+str(call) for call in delivery['request_payload_hash_errors'])
    fit_wall = total(fits, 'elapsed_seconds')
    elapsed = total(screens, 'elapsed_seconds')
    result.update(available=True, report_status=report.get('status'), run_directory=str(work),
        screening_plan=screen_plan, screening_report_summary=report.get('screening'),
        counts={'considered': len(screens), 'with_observations': sum(bool(row.get('observations')) for row in screens),
            'physical_fit_attempts': len(fits), 'physical_successes': sum(row.get('status') == 'ok' for row in fits),
            'cached_baseline_uses': cached_uses, 'paired_rungs': paired_rungs,
            'reason_counts': dict(Counter(row.get('reason', 'missing') for row in screens)),
            'action_counts': dict(Counter(row.get('action', 'missing') for row in screens)),
            'family_counts': dict(Counter(row.get('candidate_family', 'missing') for row in screens)),
            'primary_fits': len(trials), 'secondary_physical_fits': (report.get('secondary_fit_budget') or {}).get('actual'),
            'refit_attempts': len(refits)},
        timing={'screening_elapsed_seconds': elapsed, 'physical_screen_fit_seconds': fit_wall,
            'non_fit_overhead_estimate_seconds': elapsed-fit_wall,
            'engine_wall_seconds': report.get('engine_wall_seconds'),
            'screening_fraction_of_engine_wall': elapsed/report['engine_wall_seconds']
                if number(report.get('engine_wall_seconds')) and report['engine_wall_seconds'] > 0 else None,
            'time_saved_by_unrun_full_models_is_not_observed': True},
        physical_fits=[{**picked(row, ('trial_id', 'status', 'purpose', 'elapsed_seconds', 'actual_training_rows',
                'actual_validation_rows', 'actual_training_target_rows', 'training_completed', 'worker_started',
                'feature_applied', 'feature_code_sha256', 'publication_authorized', 'fidelity', 'execution_settings')),
            'failure_category': (row.get('failure') or {}).get('category')} for row in fits],
        hypotheses=rows, llm_delivery=delivery,
        llm_usage=picked(report.get('llm_usage'), ('calls', 'successful_calls', 'schema_errors', 'wall_seconds',
            'prompt_tokens_observed', 'completion_tokens_observed', 'calls_without_complete_usage',
            'calls_by_purpose', 'proposals_accepted', 'feature_codes_accepted', 'stopping_reason')),
        harness=picked(report.get('harness'), ('execution', 'stop_reason', 'feedback_completed', 'feedback_failed')),
        selected_members=[{'trial_id': member.get('trial_id'), 'weight': member.get('weight'),
            'ancestry': lineage(member.get('trial_id'), primary)} for member in members],
        publication=picked(report.get('submission_provenance'), ('source', 'trained_prediction', 'full_refit_complete', 'members')),
        selection_guard=selection.get('selection_guard'),
        screening_absent_from_primary_and_selection=not(set(indexed_fits)&(set(primary)|selected_ids)),
        engine_event_counts=dict(Counter(row.get('event', 'missing') for row in engine_events if isinstance(row, dict))),
        research_screening_result_count=sum(row.get('tool') == 'screen_hypothesis' for row in research if isinstance(row, dict)),
        issues=sorted(set(issues)))
    return result


def build_audit(root):
    reader = Reader(root)
    plan, jobs, receipts, comparison, compared = barrier(reader)
    runs = {}
    for key in jobs:
        try:
            runs[key] = audit_run(reader, key, receipts[key], compared[key])
        except (AuditError, TypeError, KeyError, AttributeError) as error:
            # An unreadable failed attempt stays visible. Do not invent zero
            # work or a usable quality result when evidence cannot be audited.
            runs[key] = {'job': key, 'available': False, 'technical_pass': receipts[key].get('passed'),
                'reason': 'completed_evidence_not_auditable', 'error_type': type(error).__name__,
                'issues': ['completed_evidence_not_auditable']}
        prefix = 'runs/'+key+'/'
        artifact_hashes = receipts[key].get('artifact_sha256') or {}
        binding = {'checked_json_artifacts': 0, 'missing_from_receipt': [], 'hash_mismatches': []}
        for path, actual_sha in reader.hashes.items():
            if not path.startswith(prefix) or path == prefix+'harness_receipt.json':
                continue
            relative = path[len(prefix):]
            if relative not in artifact_hashes:
                binding['missing_from_receipt'].append(relative)
            elif artifact_hashes[relative] != actual_sha:
                binding['hash_mismatches'].append(relative)
            else:
                binding['checked_json_artifacts'] += 1
        runs[key]['receipt_json_artifact_binding'] = binding
        if binding['missing_from_receipt'] or binding['hash_mismatches']:
            runs[key].setdefault('issues', []).append('unbound_or_changed_completed_json_artifact')
    output = {'schema_version': 1, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'study_root': str(reader.root), 'barrier': {'completed_receipts': 8, 'comparison_exists': True,
            'evaluation_marker_verified': True, 'plan_sha256': reader.hashes['comparison_plan.json']},
        'data_access': {'only_json_jsonl': True, 'outer_arrays_read': False, 'predictions_read': False,
            'models_loaded': False, 'scoring_or_model_api_called': False},
        'settings': plan.get('settings'), 'runs': runs,
        'existing_comparisons': [{key: row.get(key) for key in ('case', 'metric', 'scope',
            'assigned_live_comparison', 'both_arms_full_llm_training_comparison')} for row in comparison['cases']],
        'limitations': [
            'Single seeded release comparison with stochastic live LLM responses; no isolated causal estimate of screening.',
            'Both arms use live LLM. A release difference does not measure LLM versus no LLM.',
            'Small-data curve bounds are adaptive conditional diagnostics, not formal generalization intervals.',
            'Temporal and infeasible tasks deliberately bypass subset screening.',
            'Observed screening time is a cost; avoided full-fit runtime is counterfactual and is not measured.',
            'Delivered or accurately cited evidence does not establish correct reasoning or explain quality causally.',
            'Saved metadata and receipt audits are inspected; input arrays/predictions are not independently rescored.',
            'Original hackathon partitions were already exposed. New public holdouts retain their declared source limitations.',
            'Failures remain failures and are not counted as quality wins. No SOTA or Boosters score is inferred.'],
        'evidence_sha256': reader.hashes}
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    require(not args.output.exists(), 'Audit output already exists; no overwrite')
    output = build_audit(args.study)
    output['auditor_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    encoded = json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(encoded)
    print(json.dumps({'audit': str(args.output.resolve()), 'runs': len(output['runs']),
                      'metadata_issues': sum(len(row.get('issues', [])) for row in output['runs'].values())}))


if __name__ == '__main__':
    main()
