"""Narrow additive compatibility audit for known bounded research prose.

No agent imports, models, predictions or label reads. All execution fields and
claims remain exact; only action.reason's declared 240-character prefix is
recognized. Existing source/fit/citation audits must still be run by the caller.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

REASON_LIMIT = 240


def exact(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (left.keys() == right.keys() and all(isinstance(k, str) and
                exact(left[k], right[k]) for k in left))
    if isinstance(left, list):
        return len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and not (math.isfinite(left) and math.isfinite(right)):
        return False
    return left is None or isinstance(left, (str, bool, int, float)) and left == right


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def bounded_reason_matches(saved, delivered):
    """No omissions, numeric coercions, nested edits or arbitrary text prefixes."""
    if not isinstance(saved, dict) or not isinstance(delivered, dict):
        return False
    reason, visible = saved.get('reason'), delivered.get('reason')
    if (not isinstance(reason, str) or not isinstance(visible, str)
            or len(reason) <= REASON_LIMIT or len(visible) != REASON_LIMIT
            or reason[:REASON_LIMIT] != visible or saved.keys() != delivered.keys()):
        return False
    return exact({k: v for k, v in saved.items() if k != 'reason'},
                 {k: v for k, v in delivered.items() if k != 'reason'})


def _one(rows, predicate):
    matches = [r for r in rows if isinstance(r, dict) and predicate(r)]
    if len(matches) != 1:
        raise ValueError('missing_or_ambiguous_identity')
    return matches[0]


def _proof(error, events, results):
    if (not isinstance(error, dict) or set(error) != {'reason', 'call', 'trial_id', 'field'}
            or error.get('reason') != 'visible_result_identity_mismatch'
            or error.get('field') != 'action' or type(error.get('call')) is not int
            or error['call'] < 1 or not isinstance(error.get('trial_id'), str)):
        raise ValueError('not_exact_supported_error')
    call, identity = error['call'], error['trial_id']
    saved = _one(results, lambda r: r.get('trial_id') == identity)
    request = _one(events, lambda r: r.get('event') == 'request' and r.get('call') == call)
    if not re.fullmatch('[0-9a-f]{64}', str(request.get('request_sha256', ''))):
        raise ValueError('request_identity_missing')
    context = _one(events, lambda r: r.get('event') == 'request_context' and r.get('call') == call)
    payload = context.get('payload')
    if not isinstance(payload, dict):
        raise ValueError('payload_missing')
    payload_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if payload_hash != request.get('payload_sha256') or payload_hash != context.get('payload_sha256'):
        raise ValueError('payload_hash_mismatch')
    summary = request.get('evidence_summary', {})
    visible = _one(summary.get('research_result_evidence', []), lambda r: r.get('trial_id') == identity)
    delivered = _one(payload.get('research_results', []), lambda r: r.get('trial_id') == identity)
    action = saved.get('action')
    if (not isinstance(action, dict) or not isinstance(saved.get('tool'), str)
            or action.get('tool') != saved['tool'] or visible.get('tool') != saved['tool']
            or delivered.get('tool') != saved['tool'] or not exact(visible.get('action'), delivered.get('action'))
            or not bounded_reason_matches(action, visible.get('action'))):
        raise ValueError('action_is_not_exact_bounded_prose_only')
    return {'call': call, 'trial_id': identity, 'field': 'action',
        'request_sha256': request['request_sha256'], 'payload_sha256': payload_hash,
        'saved_result_sha256': digest(saved), 'saved_action_sha256': digest(action),
        'delivered_action_sha256': digest(delivered['action']),
        'source_reason_characters': len(action['reason']), 'delivered_reason_characters': REASON_LIMIT,
        'execution_and_claim_fields_exact': True}


def supplement_research_audit(raw_audit, events, results):
    """Return a copy. Remove only enumerated, independently proved prose errors."""
    out = copy.deepcopy(raw_audit)
    out['raw_before_bounded_prose_supplement'] = copy.deepcopy(raw_audit)
    removed, proofs, remaining, rejected = [], [], [], []
    errors = raw_audit.get('errors')
    if not isinstance(errors, list):
        out['bounded_prose_supplement'] = {'applied': False, 'proofs': [],
            'reason': 'missing_enumerated_errors', 'quality_or_selection_required': False}
        return out
    for error in errors:
        try:
            proof = _proof(error, events, results)
        except (ValueError, TypeError, KeyError, OverflowError):
            remaining.append(copy.deepcopy(error))
            if isinstance(error, dict) and error.get('field') == 'action':
                rejected.append(copy.deepcopy(error))
        else:
            proofs.append(proof)
            removed.append(copy.deepcopy(error))
    out['errors'] = remaining
    if removed:
        out['passed'] = not remaining
    out['bounded_prose_supplement'] = {'applied': bool(removed), 'removed_exact_errors': removed,
        'proofs': proofs, 'unverified_action_errors_preserved': rejected,
        'rule': 'Only action.reason exactly equals saved reason[:240]; every other field/type is unchanged.',
        'quality_or_selection_required': False}
    return out


def supplement_frozen_audit(frozen_audit, work):
    """Hook after existing research/screening/ensemble audits; never mutates them."""
    work = Path(work)
    event_path, result_path = work / 'llm_events.jsonl', work / 'research_results.json'
    events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()] if event_path.is_file() else []
    results = json.loads(result_path.read_text()) if result_path.is_file() else []
    if not isinstance(results, list):
        raise ValueError('research_results_must_be_list')
    out = copy.deepcopy(frozen_audit)
    raw = out.get('research_audit')
    if not isinstance(raw, dict):
        raise ValueError('research_audit_missing')
    revised = supplement_research_audit(raw, events, results)
    out['research_audit'] = revised
    if revised['bounded_prose_supplement']['applied']:
        out.setdefault('checks', {})['research_evidence_integrity'] = revised.get('passed') is True
    out['v28_bounded_prose_audit'] = {'schema_version': 1,
        'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'evidence_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (event_path, result_path) if p.is_file()},
        **copy.deepcopy(revised['bounded_prose_supplement'])}
    return out
