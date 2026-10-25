"""Predeclared, metadata-only compatibility for one exact V22 error-tail alias.

V22 decision_record emits str(error)[-240:] and request_evidence_summary hashes
the delivered string. The legacy auditor accepts only raw/-1200/-2500. This
supplement proves that specific representation change against the pinned source,
unique trial/request/context/response, payload hash and typed outcome fields.
It never reconstructs missing repair citations or changes treatment evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

ERROR_TAIL_CHARACTERS = 240
V22_ARCHIVE_SHA256 = 'ea042b34314b010f1a8d7f8241155468fb9ecf8fee90a885c578c7e4500b235a'
V22_SOURCE_SHA256 = {
    'frankenml_context.py': '2beea6091fa8bfb9828eb2e3b765fe0c9e9464f9a12576f7a6f13fb84c73ac25',
    'frankenml_llm.py': '512d42915abff101140ce6ff71d2b87d0a27e01dfd0e15d3ef066fc27d6209cd',
}
REQUIRED_GATES = {
    'all_trained_fact_citations_match_exact_requests',
    'feedback_outcomes_match_trials',
    'prior_execution_failure_feedback_when_applicable',
    'request_identity_unique_and_present',
    'successful_responses_bound_to_requests',
}


def sha_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def digest(value):
    return sha_text(json.dumps(value, sort_keys=True, ensure_ascii=False,
                               separators=(',', ':'), allow_nan=False))


def exact(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and not (math.isfinite(left) and math.isfinite(right)):
        return False
    return left is None or isinstance(left, (str, bool, int, float)) and left == right


def _one(rows, predicate):
    if not isinstance(rows, list):
        raise ValueError('rows_must_be_list')
    matches = [row for row in rows if isinstance(row, dict) and predicate(row)]
    if len(matches) != 1:
        raise ValueError('missing_or_ambiguous_identity')
    return matches[0]


def _visible_record(payload, identity):
    # Exact iteration/last-wins projection of the pinned request_evidence_summary.
    records = []
    for key in ('evidence', 'recent_experiments', 'parents'):
        if isinstance(payload.get(key), list):
            records.extend(row for row in payload[key] if isinstance(row, dict))
    for key in ('measured_parent', 'latest_execution_failure'):
        if isinstance(payload.get(key), dict):
            records.append(payload[key])
    matching = [row for row in records if row.get('trial_id') == identity]
    if not matching:
        raise ValueError('missing_delivered_trial')
    return matching[-1]


def _visible_summary(row):
    item = {key: row[key] for key in ('trial_id', 'status', 'score', 'utility') if key in row}
    diagnostics = row.get('diagnostics', {})
    item['diagnostic_keys'] = sorted(diagnostics) if isinstance(diagnostics, dict) else []
    if row.get('error'):
        item['error_sha256'] = sha_text(str(row['error']))
    candidate = row.get('candidate', {})
    if isinstance(candidate, dict) and candidate.get('parent_id'):
        item['parent_id'] = candidate['parent_id']
    return item


def _proof(error, events, trials):
    if (not isinstance(error, dict) or set(error) != {'call', 'reason', 'trial_id'}
            or error.get('reason') != 'error_mismatch' or type(error.get('call')) is not int
            or error['call'] < 1 or not isinstance(error.get('trial_id'), str)
            or not error['trial_id']):
        raise ValueError('unsupported_error_shape')
    identity, call = error['trial_id'], error['call']
    trial = _one(trials, lambda row: row.get('trial_id') == identity)
    request = _one(events, lambda row: row.get('event') == 'request' and exact(row.get('call'), call))
    context = _one(events, lambda row: row.get('event') == 'request_context' and exact(row.get('call'), call))
    response = _one(events, lambda row: row.get('event') == 'response' and exact(row.get('call'), call))
    request_sha = request.get('request_sha256')
    if not isinstance(request_sha, str) or re.fullmatch('[0-9a-f]{64}', request_sha) is None:
        raise ValueError('missing_exact_request_identity')
    if len([row for row in events if isinstance(row, dict) and row.get('event') == 'request'
            and row.get('request_sha256') == request_sha]) != 1:
        raise ValueError('ambiguous_request_hash')
    if (response.get('status') != 'ok' or not isinstance(response.get('response'), str)
            or not response['response'].strip() or not isinstance(response.get('response_model'), str)
            or not response['response_model'].strip()):
        raise ValueError('no_successful_provider_response')
    for key in ('call', 'purpose', 'request_sha256', 'payload_sha256', 'message_sha256', 'evidence_summary'):
        if key not in request or not exact(request[key], response.get(key)):
            raise ValueError('response_request_identity_mismatch')
    if context.get('purpose') != request.get('purpose'):
        raise ValueError('context_purpose_mismatch')
    payload = context.get('payload')
    if not isinstance(payload, dict):
        raise ValueError('missing_delivered_payload')
    payload_sha = sha_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    if context.get('payload_sha256') != payload_sha or request.get('payload_sha256') != payload_sha:
        raise ValueError('delivered_payload_hash_mismatch')
    summary = request.get('evidence_summary')
    if not isinstance(summary, dict):
        raise ValueError('missing_request_summary')
    summarized = _one(summary.get('trial_evidence'), lambda row: row.get('trial_id') == identity)
    delivered = _visible_record(payload, identity)
    if not exact(summarized, _visible_summary(delivered)):
        raise ValueError('summary_differs_from_delivered_payload')
    for key in ('status', 'score', 'utility'):
        if key not in trial or key not in delivered or not exact(trial[key], delivered[key]):
            raise ValueError('typed_outcome_mismatch')
    if not isinstance(trial['status'], str) or trial['status'] in ('ok', 'pending', 'running', ''):
        raise ValueError('not_failed_trial')
    raw, tail = trial.get('error'), delivered.get('error')
    if (not isinstance(raw, str) or len(raw) <= ERROR_TAIL_CHARACTERS
            or not isinstance(tail, str) or len(tail) != ERROR_TAIL_CHARACTERS
            or tail != raw[-ERROR_TAIL_CHARACTERS:]):
        raise ValueError('not_exact_240_character_error_tail')
    if summarized.get('error_sha256') != sha_text(tail):
        raise ValueError('delivered_error_hash_mismatch')
    return {'call': call, 'trial_id': identity, 'request_sha256': request_sha,
            'payload_sha256': payload_sha, 'response_sha256': digest(response),
            'source_trial_sha256': digest(trial), 'original_error_sha256': sha_text(raw),
            'delivered_error_sha256': sha_text(tail), 'original_error_characters': len(raw),
            'delivered_error_characters': ERROR_TAIL_CHARACTERS,
            'typed_outcomes_exact': True, 'source_summary_projection_exact': True}


def _supplement_llm_audit(raw, events, trials):
    out = copy.deepcopy(raw)
    errors, gates = raw.get('feedback_mismatches'), raw.get('gates')
    supplement = {'applied': False, 'removed_exact_errors': [], 'proofs': [], 'rejected': []}
    if (not isinstance(errors, list) or not isinstance(gates, dict)
            or not REQUIRED_GATES <= gates.keys() or any(type(v) is not bool for v in gates.values())
            or type(raw.get('passed')) is not bool or raw['passed'] != all(gates.values())
            or gates['feedback_outcomes_match_trials'] != (not errors)):
        supplement['reason'] = 'unexplained_or_malformed_raw_audit_preserved'
        return out, supplement
    remaining = []
    for error in errors:
        try:
            proof = _proof(error, events, trials)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            remaining.append(copy.deepcopy(error))
            supplement['rejected'].append({'error': copy.deepcopy(error), 'reason': str(exc)})
        else:
            supplement['removed_exact_errors'].append(copy.deepcopy(error))
            supplement['proofs'].append(proof)
    if supplement['proofs']:
        supplement['applied'] = True
        out['feedback_mismatches'] = remaining
        out['gates']['feedback_outcomes_match_trials'] = not remaining
        out['passed'] = all(value is True for value in out['gates'].values())
    return out, supplement


def supplement_frozen_audit(frozen_audit, work, *, arm):
    """Return a copy with the original retained; caller recomputes treatment.

    The outer harness must still verify its exact archive/source inventory,
    technical gates, citations and publication. Only V22 is in this rule's scope.
    """
    out = copy.deepcopy(frozen_audit)
    out['raw_before_v29_compatibility'] = copy.deepcopy(frozen_audit)
    detail = {'schema_version': 1, 'arm': arm, 'applied': False,
        'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'pinned_archive_sha256': V22_ARCHIVE_SHA256,
        'rule': 'Pinned V22 decision_record error[-240:] and exact delivered request summary only.',
        'quality_or_selection_required': False, 'repair_provenance_reconstruction_allowed': False}
    out['v29_compatibility_audit'] = detail
    if arm != 'v22':
        detail['reason'] = 'not_applicable_to_arm'
        return out
    work = Path(work)
    try:
        source = work.parent.parent
        source_sha = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                      for name in V22_SOURCE_SHA256}
        detail['source_sha256'] = source_sha
        if source_sha != V22_SOURCE_SHA256:
            raise ValueError('source_not_exact_pinned_v22')
        paths = (work / 'llm_events.jsonl', work / 'trials.json')
        detail['evidence_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        events = [json.loads(line) for line in paths[0].read_text().splitlines() if line.strip()]
        trials = json.loads(paths[1].read_text())
        raw = out.get('llm_audit')
        if not isinstance(raw, dict) or not isinstance(trials, list):
            raise ValueError('malformed_llm_audit_or_trials')
        revised, supplement = _supplement_llm_audit(raw, events, trials)
        detail.update(supplement)
        out['llm_audit'] = revised
        if supplement['applied']:
            checks = out.get('checks')
            # Never create a previously absent gate or explain an unrelated false gate.
            if isinstance(checks, dict) and checks.get('llm_evidence_integrity') is raw.get('passed'):
                checks['llm_evidence_integrity'] = revised['passed']
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        detail['reason'] = str(exc)
    return out
