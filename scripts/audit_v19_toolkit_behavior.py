#!/usr/bin/env python3
"""Read only JSON/JSONL evidence from a V19 toolkit comparison.

Never import model/runner code or open tables, arrays, predictions, credentials
or models. The output distinguishes proposal, fit, delivery, citation and
selection. None proves causal benefit or outer quality. Incomplete snapshots
require --allow-incomplete and are never promoted to completed runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

BASE_PATH = Path(__file__).with_name('audit_v18_full_budget.py')
_spec = importlib.util.spec_from_file_location('v19_saved_behavior_base', BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
ARMS = ('toolkit_off', 'toolkit_on')
TOOLS = ('inspect_trial', 'validate_recipe_pair', 'inspect_data', 'inspect_errors', 'ablate_feature_code')
objects, mapping, number = base.objects, base.mapping, base.numeric


def text_hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str): return None
    if (len(value) > 220 or not re.fullmatch(r'[A-Za-z0-9_.:/-]+', value)
            or re.search(r'(?:oc_sk_|sk-|Bearer)', value, re.I)):
        return 'redacted_sha256:' + text_hash(value)
    return value


class Evidence(base.Evidence):
    def __init__(self, root):
        super().__init__(); self.root = Path(root).resolve()

    def read(self, path, default=None):
        path = Path(path)
        if path.suffix not in {'.json', '.jsonl'} or not path.resolve().is_relative_to(self.root):
            raise ValueError('Only contained JSON/JSONL evidence may be read')
        return super().read(path, default)


def criterion(result):
    declared = result.get('acceptance_criterion', mapping(result.get('action')).get('acceptance_criterion'))
    if declared is None: return {'state': 'not_structured', 'machine_evaluated': False}
    if (not isinstance(declared, dict) or set(declared) != {'minimum_utility_gain', 'require_all_folds'}
            or not number(declared.get('minimum_utility_gain')) or type(declared.get('require_all_folds')) is not bool):
        return {'state': 'invalid_structured_criterion', 'machine_evaluated': False}
    audit = mapping(mapping(result.get('diagnostics')).get('validation_audit') or result.get('validation_audit'))
    folds = objects(audit.get('folds')); gains = [f.get('utility_gain') for f in folds]
    planned = mapping(result.get('validation_plan', result.get('plan'))).get('folds_created', len(folds))
    complete = (result.get('status') == 'ok' and audit.get('available') is not False and folds
        and number(planned) and number(audit.get('paired_folds'))
        and result.get('budget_stopped_before_fold') is None and not audit.get('missing_or_failed_folds', 0)
        and audit.get('paired_folds') == planned == len(folds) and all(number(g) for g in gains)
        and len({f.get('fold_id') for f in folds}) == len(folds)
        and all(isinstance(f.get('fold_id'), str) and f.get('fold_id')
                    and f.get('candidate_status', 'ok') == f.get('parent_status', 'ok') == 'ok' for f in folds))
    if not complete: return {'state': 'inconclusive', 'machine_evaluated': False}
    gain = min(gains) if declared['require_all_folds'] else math.fsum(gains) / len(gains)
    return {'state': 'passed' if gain > declared['minimum_utility_gain'] else 'failed',
        'machine_evaluated': True, 'observed_criterion_gain': gain,
        'minimum_utility_gain': declared['minimum_utility_gain'], 'require_all_folds': declared['require_all_folds']}


def adverse(result):
    audit = mapping(mapping(result.get('diagnostics')).get('validation_audit') or result.get('validation_audit'))
    gains = [f.get('utility_gain') for f in objects(audit.get('folds'))]
    gains += [audit.get('mean_utility_gain'), audit.get('min_utility_gain')]
    return any(number(v) and v < 0 for v in gains) or criterion(result)['state'] == 'failed'


def code_sha(candidate):
    candidate = mapping(candidate)
    if isinstance(candidate.get('feature_code'), str) and candidate['feature_code']:
        return text_hash(candidate['feature_code'])
    return identifier(candidate.get('feature_code_sha256'))


def fitted(candidate):
    candidate = mapping(candidate)
    config = mapping(candidate.get('features')).get('fitted_transforms')
    if config is None:
        config = mapping(mapping(candidate.get('overrides')).get('features')).get('fitted_transforms')
    if not isinstance(config, dict) or not any(config.get(k) for k in ('numeric', 'groups')):
        return None
    return {'sha256': base.digest(config), 'numeric_count': len(config.get('numeric', [])),
        'group_count': len(config.get('groups', [])),
        'numeric_kinds': dict(Counter(identifier(r.get('kind')) for r in objects(config.get('numeric'))))}


def _responses(llm):
    """Parse saved structured response text, never publish it or execute code."""
    out = []
    for event in llm:
        if event.get('event') != 'response': continue
        response = event.get('response')
        try: parsed = json.loads(response) if isinstance(response, str) else None
        except (ValueError, TypeError): parsed = None
        if isinstance(parsed, list): parsed = {'candidates': parsed}
        out.append({'call': event.get('call'), 'purpose': event.get('purpose'),
            'status': event.get('status'), 'parsed': parsed if isinstance(parsed, dict) else {},
            'parseable': isinstance(parsed, dict), 'elapsed_seconds': event.get('elapsed_seconds'),
            'usage': mapping(event.get('usage')), 'usage_complete': event.get('usage_complete')})
    return out


def _claim_rows(response):
    parsed = response['parsed']
    containers = [parsed, *objects(parsed.get('candidates')), *objects(parsed.get('research_actions'))]
    return [claim for row in containers for claim in objects(row.get('evidence_claims'))]


def claim_checks(responses, contexts):
    by_call = {r.get('call'): mapping(r.get('payload')) for r in contexts}
    out = []
    for response in responses:
        facts = {r.get('fact_id'): r.get('value') for r in objects(by_call.get(response['call'], {}).get('observed_facts'))
                 if isinstance(r.get('fact_id'), str)}
        for claim in _claim_rows(response):
            fact, value = claim.get('fact_id'), claim.get('value')
            known = isinstance(fact, str) and fact in facts
            expected = facts.get(fact) if isinstance(fact, str) else None
            valid = known and ((abs(value - expected) <= 1e-6) if number(value) and number(expected)
                else type(value) is type(expected) and value == expected)
            negative_scalar = (number(value) and value < 0 and isinstance(fact, str)
                               and any(k in fact for k in ('utility_gain', 'utility_delta')))
            failed_criterion = value == 'failed' and isinstance(fact, str) and 'acceptance' in fact
            out.append({'call': response['call'], 'purpose': identifier(response['purpose']),
                'fact_id': identifier(fact), 'known_delivered_fact': known, 'scalar_value_matches': bool(valid),
                'contrary_scalar_cited': bool(valid and (negative_scalar or failed_criterion))})
    return out


def context_memory(contexts, reader, work, research):
    records = []
    indexed = {r.get('trial_id'): r for r in research}
    for context in contexts:
        payload = mapping(context.get('payload')); memory = payload.get('research_memory')
        if not isinstance(memory, dict):
            records.append({'call': context.get('call'), 'purpose': identifier(context.get('purpose')),
                'present': False, 'integrity': 'not_observed'})
            continue
        visible = objects(memory.get('negative_secondary_comparisons'))
        ids = [r.get('trial_id') for r in visible if isinstance(r.get('trial_id'), str)]
        saved_adverse = [i for i in ids if i in indexed and adverse(indexed[i])]
        archive_name = memory.get('archive_file')
        archive = None
        if isinstance(archive_name, str) and re.fullmatch(r'research_memory_[a-f0-9]{64}\.json', archive_name):
            archive = reader.read(work / archive_name, None)
        archive_rows = objects(mapping(archive).get('secondary_comparisons'))
        adverse_rows = [r for r in archive_rows if r.get('contains_negative_gain') is True
                        or mapping(r.get('acceptance')).get('evaluation') == 'failed']
        omitted = mapping(memory.get('omitted_adverse'))
        checks = {'visible_ids_are_saved_adverse_results': len(saved_adverse) == len(ids),
            'visible_ids_unique': len(set(ids)) == len(ids),
            'visible_count_matches': memory.get('adverse_comparisons_visible') == len(ids)}
        if isinstance(archive, dict):
            checks.update(archive_identity_matches=base.digest(archive) == memory.get('archive_sha256'))
        records.append({'call': context.get('call'), 'purpose': identifier(context.get('purpose')), 'present': True,
            'visible_adverse_ids': [identifier(i) for i in ids], 'declared_adverse_total': memory.get('adverse_comparisons_total'),
            'declared_adverse_visible': memory.get('adverse_comparisons_visible'),
            'declared_omitted_count': omitted.get('count'), 'omitted_identity_sha256': identifier(omitted.get('identity_sha256')),
            'all_adverse_claimed_visible': memory.get('all_adverse_comparisons_visible'),
            'archive_persisted_claim': memory.get('archive_persisted'), 'archive_read': isinstance(archive, dict),
            'archive_adverse_count': len(adverse_rows) if isinstance(archive, dict) else None,
            'latest_llm_trial_id': identifier(mapping(memory.get('latest_llm_parent_comparison')).get('trial_id')),
            'checks': checks})
        if isinstance(archive, dict):
            archived_ids = {r.get('trial_id') for r in adverse_rows}
            checks.update(adverse_total_matches_archive=memory.get('adverse_comparisons_total') == len(adverse_rows),
                visible_ids_in_archive=set(ids) <= archived_ids,
                omitted_count_matches=omitted.get('count') == len(adverse_rows) - len(ids),
                all_visible_claim_correct=memory.get('all_adverse_comparisons_visible') is (len(ids) == len(adverse_rows)))
        records[-1]['integrity'] = 'observed_violation' if not all(checks.values()) else ('observed_pass' if isinstance(archive, dict) else 'archive_not_observed')
    return {'requests': records, 'final_review': next((r for r in reversed(records) if r['purpose'] == 'review'), None),
        'limitation': 'Delivered is not understood. Omitted evidence with an explicit count/hash is still omitted; archive persistence does not prove the LLM retrieved it.'}


def _saved_call(*records):
    """Use explicit provenance only; proximity in a JSONL file is not a call link."""
    values = [mapping(row.get('evidence_audit')).get('call') for row in records if isinstance(row, dict)]
    calls = {v for v in values if type(v) is int and v > 0}
    return next(iter(calls)) if len(calls) == 1 else None


def _parent_path(candidate, target, indexed):
    """Follow only saved parent_id edges, never reference_ids or similar code."""
    if not isinstance(target, str): return None
    parent = mapping(candidate).get('parent_id'); path = []; visited = set()
    while isinstance(parent, str) and parent not in visited:
        visited.add(parent); path.append(parent)
        if parent == target: return path
        parent = mapping(mapping(indexed.get(parent)).get('candidate')).get('parent_id')
    return None


def _effective_code(candidate, record=None):
    """Separate observed absence from missing or conflicting recipe evidence."""
    candidate, record = mapping(candidate), mapping(record)
    configs = [r for r in (candidate.get('effective_config'), record.get('effective_config')) if isinstance(r, dict)]
    hashes = {value for value in [code_sha(candidate), code_sha(record), *(code_sha(c) for c in configs)] if value}
    if len(hashes) > 1: return None, 'conflicting_code_evidence'
    if hashes and any(isinstance(c.get('family'), str) and not code_sha(c) for c in configs):
        return None, 'conflicting_code_evidence'
    if hashes: return next(iter(hashes)), 'code_identity_observed'
    if candidate.get('feature_request') or any(c.get('feature_request') for c in configs):
        return None, 'unresolved_feature_request'
    if isinstance(candidate.get('family'), str) or any(isinstance(c.get('family'), str) for c in configs):
        return None, 'code_absent_in_saved_recipe'
    return None, 'recipe_evidence_missing'


def ablation_followup(result, llm, trials, cited_calls=(), contrary_calls=()):
    """Report accepted/executed descendants independently of a failed criterion.

    A raw parent override may omit code entirely. Its saved materialized recipe
    is authoritative; reconstructing inheritance from the raw response is not.
    Proposal-call provenance is never execution chronology: built-in mutations
    can inherit an earlier LLM evidence_audit unchanged.
    """
    target = mapping(result.get('action')).get('trial_id')
    expected = code_sha(result.get('candidate_recipe'))
    initiating = mapping(result.get('evidence_audit')).get('call')
    indexed = {r['trial_id']: r for r in trials if isinstance(r.get('trial_id'), str)}
    accepted = [c for e in llm if e.get('event') == 'proposals' for c in objects(e.get('accepted'))]
    accepted_rows, executed_rows = [], []
    if result.get('tool') != 'ablate_feature_code' or not expected:
        return {'available': False, 'accepted_descendants': [], 'executed_descendants': []}

    def summarize(candidate, record=None):
        path = _parent_path(candidate, target, indexed)
        if path is None: return None
        call = _saved_call(candidate, record)
        linkage = 'explicit_evidence_audit' if call is not None else 'unknown'
        # A worker may omit the audit field. Link only by exact saved candidate
        # identity, parent and effective recipe; ID equality alone is unsafe.
        explicit_calls = [mapping(r.get('evidence_audit')).get('call') for r in (candidate, mapping(record))]
        if call is None and record is not None and not any(type(c) is int and c > 0 for c in explicit_calls):
            effective = mapping(record.get('effective_config'))
            matches = [c for c in accepted if isinstance(candidate.get('id'), str)
                and c.get('id') == candidate['id'] and c.get('parent_id') == candidate.get('parent_id')
                and effective and isinstance(c.get('effective_config'), dict)
                and base.digest(c['effective_config']) == base.digest(effective)
                and _effective_code(c) == _effective_code(candidate, record)]
            if len(matches) == 1:
                call = _saved_call(matches[0])
                if call is not None: linkage = 'unique_exact_accepted_candidate'
        actual, state = _effective_code(candidate, record)
        retained = actual == expected if actual else False if state == 'code_absent_in_saved_recipe' else None
        inherited = call is not None and 'builtin' in (candidate.get('origin'), mapping(record).get('origin'))
        after = call > initiating if not inherited and type(call) is int and type(initiating) is int else None
        return {'candidate_id': identifier(candidate.get('id')), 'parent_id': identifier(candidate.get('parent_id')),
            'saved_parent_path': [identifier(p) for p in path], 'proposal_call': call, 'proposal_call_linkage': linkage,
            'proposal_call_source_is_inherited': inherited,
            'proposal_after_research_initiating_call': after,
            'code_sha256': actual, 'code_evidence': state, 'retains_ablated_code': retained,
            'proposal_call_cites_result': call in cited_calls if call is not None and not inherited else None,
            'proposal_call_cites_contrary_scalar': call in contrary_calls if call is not None and not inherited else None}

    for candidate in accepted:
        row = summarize(candidate)
        if row is not None: accepted_rows.append(row)
    for record in trials:
        candidate = mapping(record.get('candidate')); row = summarize(candidate, record)
        if row is None: continue
        row.update(trial_id=identifier(record.get('trial_id')), status=identifier(record.get('status')),
            origin=identifier(record.get('origin', candidate.get('origin'))),
            worker_started=record.get('worker_started') is True,
            training_completed=record.get('training_completed') is True,
            feature_applied=record.get('feature_applied') is True,
            executed_with_ablated_code=(record.get('feature_applied') is True
                and record.get('worker_started') is True and row['retains_ablated_code'] is True),
            execution_after_research=None, execution_chronology='not_reconstructed')
        executed_rows.append(row)
    return {'available': True, 'target_trial_id': identifier(target), 'code_sha256': expected,
        'acceptance_state': criterion(result)['state'], 'source_action_replay': bool(result.get('cached_from')),
        'accepted_descendants': accepted_rows, 'trial_descendants': executed_rows,
        'executed_descendants': [r for r in executed_rows if r['worker_started']],
        'accepted_retaining_with_later_proposal_call_count': sum(r['proposal_after_research_initiating_call'] is True and r['retains_ablated_code'] is True for r in accepted_rows),
        'executed_retaining_with_later_proposal_call_count': sum(r['proposal_after_research_initiating_call'] is True and r['executed_with_ablated_code'] for r in executed_rows),
        'executed_retaining_total_count': sum(r['executed_with_ablated_code'] for r in executed_rows),
        'executed_retaining_execution_chronology_unknown_count': sum(r['executed_with_ablated_code'] for r in executed_rows),
        'unknown_proposal_call_accepted_count': sum(r['proposal_call'] is None for r in accepted_rows),
        'unknown_proposal_call_trial_count': sum(r['proposal_call'] is None for r in executed_rows),
        'unknown_proposal_order_trial_count': sum(r['proposal_after_research_initiating_call'] is None for r in executed_rows),
        'limitation': 'Only explicit saved parent edges establish descent. Acceptance, code application, worker execution and successful training are distinct. Proposal-call order is not execution order; built-in mutations may inherit an earlier LLM call, so their current proposal order stays unknown. No execution chronology is reconstructed here. A zero later-proposal count does not imply that code was not executed after research. Retaining code does not establish that its failed criterion was understood or ignored. For action replay, proposal-call comparison refers to the original initiating call.'}


def research_audit(research, physical, llm, contexts, responses, claims, trials=()):
    index = {r.get('trial_id'): r for r in research}
    fits = {r.get('trial_id'): r for r in physical if isinstance(r.get('trial_id'), str)}
    payloads = {r.get('call'): mapping(r.get('payload')) for r in contexts}
    requests = [e for e in llm if e.get('event') == 'research_action_proposed']
    raw_requests = [a for r in responses for a in objects(r['parsed'].get('research_actions'))]
    tools, rows, references = {}, [], []
    seen_physical = set()
    for result in research:
        rid, tool = result.get('trial_id'), result.get('tool')
        initiating = mapping(result.get('evidence_audit')).get('call')
        audit = mapping(mapping(result.get('diagnostics')).get('validation_audit'))
        actual, cached, unavailable, replay = [], [], [], bool(result.get('cached_from'))
        for side, values in mapping(result.get('evaluations')).items():
            for value in objects(values):
                fid = value.get('fit_trial_id'); present = fid in fits
                record = {'result_id': identifier(rid), 'fit_id': identifier(fid), 'side': identifier(side),
                    'fold_id': identifier(value.get('fold_id')), 'source_action_replay': replay,
                    'cached_individual_fit': value.get('cached_fit') is True,
                    'physical_evidence_found': present, 'physical_fit_previously_referenced': fid in seen_physical,
                    'execution_identity_sha256': identifier(value.get('execution_identity_sha256'))}
                references.append(record)
                if replay: continue
                if value.get('cached_fit') is True: cached.append(fid)
                elif present: actual.append(fid)
                else: unavailable.append(fid)
                if present: seen_physical.add(fid)
        feedback = []
        for call, payload in payloads.items():
            direct = any(r.get('trial_id') == rid for r in objects(payload.get('research_results')))
            memory = any(r.get('trial_id') == rid for r in objects(mapping(payload.get('research_memory')).get('negative_secondary_comparisons')))
            if direct or memory:
                feedback.append({'call': call, 'direct_result': direct, 'adverse_memory': memory,
                    'later_than_initiating_call': isinstance(call, int) and isinstance(initiating, int) and call > initiating})
        related = [c for c in claims if isinstance(rid, str) and str(c['fact_id']).startswith(rid + ':')]
        later = [c for c in related if isinstance(c['call'], int) and isinstance(initiating, int) and c['call'] > initiating]
        page = mapping(result.get('generated_code'))
        row = {'result_id': identifier(rid), 'tool': identifier(tool), 'status': identifier(result.get('status')),
            'source_action_replay': replay, 'cached_from': identifier(result.get('cached_from')),
            'initiating_call': initiating, 'elapsed_seconds': result.get('elapsed_seconds'),
            'initiating_call_may_refer_to_cached_source': replay,
            'new_training_declared': result.get('new_training_performed'), 'declared_actual_model_fits': result.get('actual_model_fits'),
            'declared_reused_model_fits': result.get('reused_model_fits'),
            'new_physical_fit_references': len(actual), 'cached_individual_fit_references': len(cached),
            'unavailable_fold_references': len(unavailable), 'diagnostic_keys': [identifier(k) for k in sorted(mapping(result.get('diagnostics')))],
            'requested_column_count': len(mapping(result.get('action')).get('columns', [])),
            'inspection_kind': identifier(mapping(result.get('inspection')).get('kind')),
            'inspection_feature_count': len(objects(mapping(result.get('inspection')).get('features'))),
            'code_page_available': page.get('available'), 'code_page_source_sha256': identifier(page.get('source_sha256')),
            'paired_folds': audit.get('paired_folds'), 'mean_inner_utility_gain': audit.get('mean_utility_gain'),
            'min_inner_utility_gain': audit.get('min_utility_gain'), 'acceptance': criterion(result),
            'adverse_secondary_evidence': adverse(result), 'feedback': feedback,
            'later_calls_citing_result': sorted({c['call'] for c in later if c['scalar_value_matches']}),
            'later_calls_citing_contrary_scalar': sorted({c['call'] for c in later if c['contrary_scalar_cited']}),
            'citation_count': len(related), 'valid_citations': sum(c['scalar_value_matches'] for c in related)}
        candidate_code = code_sha(result.get('candidate_recipe'))
        row['later_proposals_retaining_ablated_code'] = [
            {'call': r['call'], 'code_sha256': candidate_code,
             'evidence_stage': 'raw_explicit_code_or_hash_only',
             'cites_result': r['call'] in row['later_calls_citing_result'],
             'cites_contrary_scalar': r['call'] in row['later_calls_citing_contrary_scalar']}
            for r in responses if candidate_code and isinstance(initiating, int) and isinstance(r['call'], int) and r['call'] > initiating
            and any(code_sha(c) == candidate_code for c in objects(r['parsed'].get('candidates')))]
        row['ablated_code_followup'] = ablation_followup(result, llm, trials,
            row['later_calls_citing_result'], row['later_calls_citing_contrary_scalar'])
        rows.append(row)
    for tool in TOOLS:
        selected = [r for r in rows if r['tool'] == tool]
        tools[tool] = {'raw_requested': sum(a.get('tool') == tool for a in raw_requests),
            'accepted_requests': sum(mapping(e.get('action')).get('tool') == tool for e in requests),
            'results': len(selected), 'ok_results': sum(r['status'] == 'ok' for r in selected),
            'cached_action_replays': sum(r['source_action_replay'] for r in selected),
            'results_delivered_later': sum(any(f['later_than_initiating_call'] for f in r['feedback']) for r in selected),
            'citations': sum(r['citation_count'] for r in selected), 'valid_citations': sum(r['valid_citations'] for r in selected)}
    identities = Counter(base.digest({'recipe': r.get('effective_config'), 'split_hash': r.get('split_hash'),
        'execution_settings': r.get('execution_settings')}) for r in fits.values()
        if isinstance(r.get('effective_config'), dict) and r.get('split_hash') and isinstance(r.get('execution_settings'), dict))
    physical_ids = Counter(r.get('trial_id') for r in physical if isinstance(r.get('trial_id'), str))
    return {'by_tool': tools, 'results': rows, 'physical_secondary_evidence_records': len(physical),
        'unique_physical_fit_ids': len(fits), 'physical_workers_started': sum(r.get('worker_started') is True for r in fits.values()),
        'physical_training_completed': sum(r.get('training_completed') is True for r in fits.values()),
        'physical_fit_elapsed_seconds': math.fsum(r['elapsed_seconds'] for r in fits.values() if number(r.get('elapsed_seconds'))),
        'physical_execution_duplicates': {k: n for k, n in identities.items() if n > 1},
        'physical_duplicate_ids': {identifier(k): n for k, n in physical_ids.items() if n > 1},
        'physical_execution_identity_missing': len(fits) - sum(identities.values()),
        'logical_fold_references': len(references),
        'cached_individual_fit_references': sum(r['cached_individual_fit'] and not r['source_action_replay'] for r in references),
        'source_action_replay_fold_references': sum(r['source_action_replay'] for r in references),
        'fold_references': references,
        'limitations': 'Physical fits are counted from unique saved evidence IDs, not copied evaluations. Repeated references and full-action replays are separate. Valid citations prove exact delivered scalars, not interpretation or causal gain.'}


def fitted_audit(trials, refits, selection, llm, responses):
    index = {r.get('trial_id'): r for r in trials if isinstance(r.get('trial_id'), str)}
    members = []
    for member in objects(selection.get('members')):
        weight = member.get('weight')
        if not number(weight): continue
        lineage = base.ancestry(member.get('trial_id'), index)
        members.append({'trial_id': identifier(member.get('trial_id')), 'weight': weight,
            'direct_fitted_config': fitted(mapping(index.get(member.get('trial_id'))).get('candidate')),
            'fitted_ancestor_ids': [identifier(i) for i in lineage['ancestor_ids'] if fitted(index[i].get('candidate'))],
            'unresolved_ancestor_ids': [identifier(i) for i in lineage['unresolved']]})
    records = []
    for row in trials:
        config = fitted(row.get('candidate'))
        if not config: continue
        metadata = mapping(mapping(row.get('metadata')).get('features')).get('fitted_transforms')
        records.append({'trial_id': identifier(row.get('trial_id')), 'parent_id': identifier(mapping(row.get('candidate')).get('parent_id')),
            'origin': identifier(row.get('origin')), 'status': identifier(row.get('status')), 'config': config,
            'training_completed': row.get('training_completed') is True, 'worker_metadata_present': isinstance(metadata, dict),
            'retained_output_count': len(mapping(metadata).get('retained_output_columns', [])),
            'selected_descendant_weight': sum(m['weight'] for m in members if row.get('trial_id') in m['fitted_ancestor_ids'])})
    accepted = [c for e in llm if e.get('event') == 'proposals' for c in objects(e.get('accepted')) if fitted(c)]
    raw = [c for r in responses for c in objects(r['parsed'].get('candidates')) if fitted(c)]
    return {'raw_response_proposals': len(raw), 'accepted_proposals': len(accepted), 'primary_trials': records,
        'accepted_proposal_links': [{'candidate_id': identifier(c.get('id')), 'config': fitted(c),
            'matching_primary_trial_ids': [identifier(r.get('trial_id')) for r in trials
                if mapping(r.get('candidate')).get('id') == c.get('id') and c.get('id') is not None
                and fitted(r.get('candidate')) == fitted(c)]} for c in accepted],
        'successful_primary_fits': sum(r['training_completed'] and r['status'] == 'ok' for r in records),
        'worker_metadata_confirmed': sum(r['worker_metadata_present'] for r in records),
        'full_refits_with_config': sum(bool(fitted(r.get('candidate'))) for r in refits),
        'successful_full_refits_with_config': sum(bool(fitted(r.get('candidate'))) and r.get('status') == 'ok'
            and r.get('training_completed') is True for r in refits), 'selection_members': members,
        'selected_direct_weight': sum(m['weight'] for m in members if m['direct_fitted_config']),
        'selected_ancestry_weight': sum(m['weight'] for m in members if m['fitted_ancestor_ids']),
        'causal_contribution_established': False,
        'limitation': 'Raw and accepted proposal counts are separate; normalization can change config hashes. Ancestors may use transforms removed by a descendant, so direct and ancestry weights are distinct.'}


def audit_run(root, case, arm, allow_incomplete=False):
    root = Path(root).resolve(); reader = Evidence(root)
    run = root / 'arms' / arm / 'runs/adaptive' / case
    wrapper = mapping(reader.read(root / 'receipts' / arm / case / 'harness_receipt.json', {}))
    plan_path = root / 'comparison_plan.json'
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    completed = (wrapper.get('completed') is True and wrapper.get('case') == case and wrapper.get('arm') == arm
                 and wrapper.get('plan_sha256') == plan_sha and wrapper.get('outer_labels_opened') is False)
    if not completed and not allow_incomplete:
        raise ValueError('Incomplete run requires --allow-incomplete: ' + arm + '/' + case)
    work = base.resolve_work(run, reader)
    report = mapping(reader.first([run / 'report.json', run / 'task/frankenml_report.json', work / 'report.json'], {}))
    runtime = mapping(reader.first([run / 'runtime.json', run / 'task/frankenml_runtime.json'], {}))
    result = mapping(reader.read(run / 'result.json', {}))
    trials = objects(reader.first([work / 'trials.json', run / 'trials.json'], []))
    research = objects(reader.first([work / 'research_results.json', run / 'research_results.json'], []))
    llm = objects(reader.first([work / 'llm_events.jsonl', run / 'llm_events.json'], []))
    events = objects(reader.read(work / 'events.jsonl', []))
    selection = mapping(reader.first([work / 'selection.json', run / 'selection.json'], {}))
    refits = objects(reader.first([work / 'refits.json', run / 'refits.json'], []))
    config = mapping(reader.read(work / 'config.json', {}))
    physical = [mapping(reader.read(p, {})) for p in sorted((work / 'research_fits').glob('*/evidence.json'))]
    contexts = [e for e in llm if e.get('event') == 'request_context' and isinstance(e.get('payload'), dict)]
    responses = _responses(llm); claims = claim_checks(responses, contexts)
    review = mapping(reader.read(work / 'llm_final_review.json', {}))
    if not review: review = next((e for e in reversed(llm) if e.get('event') == 'final_review'), {})
    request_events = [e for e in llm if e.get('event') == 'request']
    legacy_budget = base.audit_budget(request_events, llm, report, review, contexts)
    rejections = [e for e in llm if e.get('event') == 'proposal_rejected']
    usage = mapping(report.get('llm_usage')); final_review = legacy_budget['review']
    primitive = lambda row, keys: {k: row.get(k) for k in keys if row.get(k) is None or isinstance(row.get(k), (int, float, bool))}
    return {'case': case, 'arm': arm, 'completed': completed, 'snapshot': not completed,
        'status': 'completed_passed' if completed and wrapper.get('passed') is True else 'completed_failed' if completed else 'incomplete_snapshot',
        'wrapper_passed': wrapper.get('passed'), 'toolkit_expected': arm == 'toolkit_on',
        'completion_scope': 'Wrapper completion identity only; full source/prediction integrity is intentionally left to the frozen runner because this auditor never reads non-JSON artifacts.',
        'toolkit_reported': usage.get('toolkit_enabled'), 'read_only_inner_evidence': True,
        'activity': {**primitive(usage, ('calls_attempted', 'successful_calls', 'wall_seconds', 'completion_tokens_observed',
            'prompt_tokens_observed', 'output_budget_charged', 'unknown_usage_calls', 'max_calls', 'max_output_tokens')),
            'run_wall_seconds': result.get('wall_seconds'), 'runtime_budget_seconds': runtime.get('budget_seconds'),
            'response_latency_seconds': [r['elapsed_seconds'] for r in responses if number(r['elapsed_seconds'])],
            'response_latency_total_seconds': math.fsum(r['elapsed_seconds'] for r in responses if number(r['elapsed_seconds'])),
            'primary_iteration_ceiling': config.get('max_trials'), 'actual_primary_trial_records': len(trials),
            'primary_training_completed': sum(r.get('training_completed') is True for r in trials),
            'full_refit_records': len(refits), 'full_refits_successful': sum(r.get('status') == 'ok' for r in refits),
            'unparseable_saved_responses': sum(not r['parseable'] for r in responses)},
        'research': research_audit(research, physical, llm, contexts, responses, claims, trials),
        'fitted_transforms': fitted_audit(trials, refits, selection, llm, responses),
        'citations': {'claims': claims, 'valid': sum(c['scalar_value_matches'] for c in claims),
            'invalid': sum(not c['scalar_value_matches'] for c in claims), 'freeform_reasoning_verified': False},
        'memory': context_memory(contexts, reader, work, research),
        'rejections': {'by_reason': dict(Counter(identifier(e.get('reason')) for e in rejections)),
            'raw_parent_override_proposals': sum(isinstance(c.get('parent_id'), str) and isinstance(c.get('overrides'), dict)
                for r in responses for c in objects(r['parsed'].get('candidates'))),
            'unknown_column_count': sum(e.get('reason') == 'unknown_feature_column' for e in rejections),
            'parent_override_related_count': sum('parent' in str(e.get('error', '')).lower() or 'override' in str(e.get('error', '')).lower() for e in rejections),
            'details': [{'reason': identifier(e.get('reason')), 'error_sha256': text_hash(e.get('error', ''))} for e in rejections]},
        'budget_and_review': {'base_admission_check': legacy_budget['admission_check'],
            **{k: final_review.get(k) for k in ('method_attempt_recorded', 'http_attempts', 'schema_valid_responses', 'accepted', 'selection_changed')},
            'status': identifier(final_review.get('status')),
            'review_skip_reason_codes': [identifier(e.get('reason')) for e in events if e.get('event') == 'llm_review_skipped'],
            'review_event_evidence_audit_passed': mapping(review.get('evidence_audit')).get('passed'),
            'legacy_scope_limit': 'Base audit predates V19 memory IDs; this extension reports exact per-call citations and memory separately, without declaring an old ID-scope validator authoritative.'},
        'refit': {'runtime_full_refit_complete': mapping(runtime.get('submission_provenance')).get('full_refit_complete'),
            'guard_trigger_count': sum(e.get('event') == 'refit_publication_rejected' for e in events),
            'completed_refits': sum(mapping(r.get('refit_completion')).get('complete') is True for r in refits)},
        'evidence_files': reader.files, 'evidence_errors': reader.errors,
        'limitations': ['No outer or causal quality conclusion is made.',
            'A saved response can be truncated/unparseable; missing proposal/citation instrumentation is not evidence of absence.',
            'Parent-override rejection count is a labeled text-pattern heuristic; reasons and hashes are retained without raw errors.',
            'Concurrent snapshots are not atomic: artifact hashes identify the exact bytes read, not a single global instant.']}


def markdown(report):
    lines = ['# V19 saved toolkit behavior audit', '',
        'JSON/JSONL evidence only. Attempts, successful fits, citations and selected ancestry are reported separately; none proves outer or causal benefit.', '',
        '| Case / arm | Completion | Physical secondary fits / completed | Cached individual refs | Fitted primary / successful | Selected fitted-transform weight: direct / ancestry | Final review |',
        '|---|---|---:|---:|---:|---:|---|']
    for row in report['runs']:
        r, f, b = row['research'], row['fitted_transforms'], row['budget_and_review']
        lines.append(f"| {row['case']} / {row['arm']} | {row['status']} | {r['unique_physical_fit_ids']} / {r['physical_training_completed']} | {r['cached_individual_fit_references']} | {len(f['primary_trials'])} / {f['successful_primary_fits']} | {f['selected_direct_weight']:.3f} / {f['selected_ancestry_weight']:.3f} | {b['status']} |")
    lines += ['', 'See JSON for per-tool requests/results/delivery/citations, negative evidence visibility and omissions, ablation criteria, repeated physical identities, exact evidence hashes and missing instrumentation.',
        '', 'A failed/inconclusive criterion may be delivered without being cited. Citing any result scalar is weaker than citing its contrary scalar. Neither verifies understanding. Full-action replay is separate from caching a single fit. An ancestor transform can be removed by a selected descendant.',
        '', 'The selected-weight column concerns only the fitted_transforms interface. It is not general LLM recipe ancestry or generated-code weight; see the separate saved evidence for those concepts.',
        '', 'Ablated-code follow-up separates raw explicit code/hash proposals, materialized accepted descendants, trial attempts and worker executions. Saved parent edges and exact code identities establish retention. Proposal-call order is not execution order: built-in descendants can inherit an earlier call. Execution chronology is not reconstructed; a zero later-proposal count does not mean there were no later executions. Criterion failure and code retention remain separate observations.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve(); reader = Evidence(root)
    plan = mapping(reader.read(root / 'comparison_plan.json', {}))
    if plan.get('purpose') != 'v19_same_source_live_llm_toolkit_off_on_with_fixed_references' or plan.get('arms') != list(ARMS):
        raise ValueError('Expected a V19 toolkit comparison plan')
    cases = args.case or plan.get('cases', [])
    if not cases or len(set(cases)) != len(cases) or any(c not in plan.get('cases', []) or not re.fullmatch(r'[A-Za-z0-9_-]+', c) for c in cases):
        raise ValueError('Select distinct safe case names from the comparison plan')
    if args.output_dir.exists(): raise FileExistsError('Use a new exclusive audit output directory')
    runs = [audit_run(root, case, arm, args.allow_incomplete) for case in cases for arm in ARMS]
    result = {'schema_version': 3, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'base_auditor_sha256': hashlib.sha256(BASE_PATH.read_bytes()).hexdigest(),
        'plan_evidence': reader.files, 'plan_errors': reader.errors,
        'archive_sha256': identifier(plan.get('archive_sha256')), 'allow_incomplete_requested': args.allow_incomplete,
        'all_requested_runs_completed': all(r['completed'] for r in runs),
        'outer_labels_read': False, 'predictions_read': False, 'models_fitted': False, 'api_calls_made': False, 'runs': runs}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / 'toolkit_behavior.json').open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
    (args.output_dir / 'toolkit_behavior.md').write_text(markdown(result))
    print(json.dumps({'output_dir': str(args.output_dir.resolve()), 'runs': len(runs),
        'all_requested_runs_completed': result['all_requested_runs_completed'], 'outer_labels_read': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
