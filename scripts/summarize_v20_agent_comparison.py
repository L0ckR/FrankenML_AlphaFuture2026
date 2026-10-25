#!/usr/bin/env python3
"""Summarize completed V20 evidence, never evaluate predictions or open labels.

Explicit invocation only. Reads comparison.json, completion/plan metadata and
sealed report.json/trials.json. Uses stdlib only; no runner/model imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'experiments/v20_rev1_agent_comparison_20261022'
LINEAGE_SOURCE_SHA256 = 'e2a29a150d6b6459230db193106c99cccd5a5bc776bb9678fcc4a98b41194dbe'
CASES = ('iranian_churn', 'parkinsons_motor', 'farm_ads_text', 'yeast_cluster',
         'shill_bidding_anomaly', 'sushi_preferences_rank', 'power_plant')
SEEDS = (20261026, 20261027)
MODES = ('offline', 'adaptive', 'previous_offline')
PREVIOUS_CASES = ('iranian_churn', 'parkinsons_motor', 'farm_ads_text', 'power_plant')
LIMITATIONS = [
    'Reads saved metrics only: no predictions, labels, model loading or rescoring.',
    'LLM/code ancestry and selected weights are structural provenance, not causal contribution.',
    'Confirmation is internal training evidence from report.selection.selection_guard; it is not the outer result.',
    'Two seeds share one outer partition. Counts across tasks do not establish statistical significance.',
    'No raw metric average across cases or task types. Failed/unavailable pairs never count as wins.',
    'Resource totals are sums of per-run wall durations, not elapsed study time; missing values remain explicit.',
    'Previous-release controls use a different engine and inner-validation policy; their gains are separate.',
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    def bad_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=bad_constant)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def identity(job):
    return f"{job['seed']}/{job['mode']}/{job['case']}"


# Exact pure function snapshot from src/frankenml_search.py. No execution or
# estimation is performed; the source-module hash is emitted in every report.
def recipe_lineage(record: dict, records: list[dict]) -> dict:
    """Resolve recipe ancestry; a builtin mutation can descend from an LLM.

    This is structural provenance, not independence of the adaptive search.
    Missing ancestors and cycles are unknown, so cannot enter a pure pool.
    """
    indexed = {r.get("trial_id"): r for r in records if r.get("trial_id")}
    if record.get("trial_id"):
        indexed[record["trial_id"]] = record
    visited, active, origins, unresolved = set(), set(), set(), set()

    def visit(row):
        identifier = row.get("trial_id")
        if identifier in active:
            unresolved.add(str(identifier))
            return
        if identifier in visited:
            return
        if identifier:
            active.add(identifier)
        candidate = row.get("candidate") or {}
        origin = row.get("origin", candidate.get("origin", "unknown"))
        origins.add(origin if origin in {"builtin", "llm"} else "unknown")
        links = [candidate.get("parent_id"), *candidate.get("reference_ids", [])]
        for parent in links:
            if not parent:
                continue
            if not isinstance(parent, str):
                unresolved.add("invalid_ancestor_reference")
                continue
            if parent not in indexed:
                unresolved.add(str(parent))
            else:
                visit(indexed[parent])
        if identifier:
            active.remove(identifier)
            visited.add(identifier)

    visit(record)
    return {"pure_builtin": origins == {"builtin"} and not unresolved,
            "contains_llm": "llm" in origins, "origins": sorted(origins),
            "unresolved_ancestor_ids": sorted(unresolved),
            "scope": "recipe ancestry only; adaptive search may have observed LLM experiments"}


def code_ancestry(record, records):
    indexed = {r.get('trial_id'): r for r in records if r.get('trial_id')}
    indexed[record.get('trial_id')] = record
    seen, code_ids, unknown = set(), set(), set()
    def visit(row):
        key = row.get('trial_id')
        if key in seen:
            return
        seen.add(key)
        candidate = row.get('candidate') or {}
        if isinstance(candidate.get('feature_code'), str) and candidate['feature_code'].strip():
            code_ids.add(key)
        for parent in [candidate.get('parent_id'), *candidate.get('reference_ids', [])]:
            if not parent:
                continue
            if isinstance(parent, str) and parent in indexed:
                visit(indexed[parent])
            else:
                unknown.add(str(parent))
    visit(record)
    return {'code_ancestor_ids': sorted(code_ids), 'unresolved_code_ancestor_ids': sorted(unknown)}


def selected_ancestry(report, trials):
    selection = report.get('selection') or {}
    members = selection.get('members') or []
    indexed = {r.get('trial_id'): r for r in trials if r.get('trial_id')}
    rows = []
    for member in members:
        key, weight = member.get('trial_id'), member.get('weight')
        if not number(weight) or weight < 0:
            raise ValueError('Invalid actual selected member weight')
        primary = indexed.get(key)
        record = dict(primary or {'trial_id': key, 'origin': 'unknown'})
        record['candidate'] = member.get('candidate', record.get('candidate', {}))
        lineage = recipe_lineage(record, trials)
        code = code_ancestry(record, trials)
        source = (record.get('candidate') or {}).get('feature_code')
        present = isinstance(source, str) and bool(source.strip())
        rows.append({'trial_id': key, 'weight': weight,
            'primary_record_available': primary is not None,
            'origin': record.get('origin', (record.get('candidate') or {}).get('origin')),
            'family': (record.get('candidate') or {}).get('family'),
            'lineage': lineage, **code, 'selected_recipe_has_code': present,
            'selected_code_sha256': hashlib.sha256(source.encode()).hexdigest() if present else None})
    return {'available': bool(members), 'members': rows,
        'selected_weight_total': sum(r['weight'] for r in rows) if rows else None,
        'llm_ancestry_weight': sum(r['weight'] for r in rows if r['lineage']['contains_llm']) if rows else None,
        'pure_builtin_weight': sum(r['weight'] for r in rows if r['lineage']['pure_builtin']) if rows else None,
        'unresolved_ancestry_weight': sum(r['weight'] for r in rows if r['lineage']['unresolved_ancestor_ids']
            or 'unknown' in r['lineage']['origins'] or not r['primary_record_available']) if rows else None,
        'current_code_weight': sum(r['weight'] for r in rows if r['selected_recipe_has_code']) if rows else None,
        'code_ancestry_weight': sum(r['weight'] for r in rows if r['code_ancestor_ids']) if rows else None,
        'causal_contribution_established': False}


def sealed_artifact(directory, receipt, name):
    path = directory / name
    expected = (receipt.get('artifacts_sha256') or {}).get(name)
    if not path.exists():
        if expected is not None:
            raise ValueError('Sealed artifact missing: ' + str(path))
        return None, None
    if expected is None or digest(path) != expected:
        raise ValueError('Unsealed or changed artifact: ' + str(path))
    return read_json(path), expected


def counter_summary(report, trials, activity):
    usage = report.get('llm_usage') or {}
    budget = report.get('secondary_fit_budget') or {}
    actual_trials = trials if trials is not None else []
    primary = [r for r in actual_trials if r.get('purpose', 'primary_search') == 'primary_search']
    failures = Counter(str(r.get('status', 'missing')) for r in primary if r.get('status') != 'ok')
    return {'wall_seconds': activity.get('wall_seconds'), 'engine_wall_seconds': report.get('engine_wall_seconds'),
        'primary_attempts': len(primary) if trials is not None else activity.get('primary_attempts'),
        'primary_successful': sum(r.get('status') == 'ok' for r in primary) if trials is not None else activity.get('primary_successful'),
        'primary_failure_status_counts': dict(failures),
        'secondary_actual_fits': budget.get('actual', activity.get('secondary_actual_fits')),
        'secondary_cache_hits': budget.get('cache_hits', activity.get('secondary_cache_hits')),
        'refit_attempts': report.get('refits_attempted', activity.get('full_refit_attempts')),
        'refit_successful': report.get('refits_successful', activity.get('full_refits_successful')),
        'api_attempts': usage.get('calls_attempted', activity.get('api_attempts')),
        'valid_api_responses': usage.get('successful_calls', activity.get('valid_api_responses')),
        'observed_completion_tokens': usage.get('completion_tokens_observed', activity.get('observed_completion_tokens')),
        'output_budget_charged': usage.get('output_budget_charged', activity.get('output_budget_charged')),
        'calls_without_complete_usage': usage.get('calls_without_complete_usage', activity.get('calls_without_complete_usage')),
        'provider_failure_count': len(activity.get('provider_failures') or []),
        'primary_cap_reached': activity.get('primary_cap_reached'),
        'stopping_events': [{k: e.get(k) for k in ('event', 'elapsed_seconds', 'trials', 'successful', 'remaining_seconds')}
                            for e in activity.get('stopping_evidence', [])]}


def build_summary(root):
    root = Path(root).resolve()
    # The marker and complete comparison must exist before any report/trial is
    # read. No code path loads preparation data or evaluator artifacts.
    marker_path, comparison_path, plan_path = (root / p for p in (
        'evaluation_started.json', 'comparison.json', 'comparison_plan.json'))
    if not all(p.is_file() for p in (marker_path, comparison_path, plan_path)):
        raise ValueError('Requires a finished comparison.json and sealed evaluation marker; no summary was written')
    marker, plan, comparison = read_json(marker_path), read_json(plan_path), read_json(comparison_path)
    plan_sha = digest(plan_path)
    if (marker.get('all_32_completed_before_labels') is not True
            or marker.get('plan_sha256') != plan_sha or comparison.get('plan_sha256') != plan_sha
            or comparison.get('gates', {}).get('all_32_completed_before_labels') is not True
            or plan.get('expected_attempts') != 32 or plan.get('engine_seeds') != list(SEEDS)
            or plan.get('cases') != list(CASES) or plan.get('previous_cases') != list(PREVIOUS_CASES)
            or comparison.get('archive_sha256') != plan.get('archive_sha256')
            or comparison.get('previous_archive_sha256') != plan.get('previous_archive_sha256')):
        raise ValueError('Comparison/marker/plan barrier mismatch')
    schedule = plan.get('schedule') or []
    expected = {(case, seed, mode) for case in CASES for seed in SEEDS for mode in MODES[:2]}
    expected |= {(case, SEEDS[0], 'previous_offline') for case in PREVIOUS_CASES}
    if len(schedule) != 32 or {(j['case'], j['seed'], j['mode']) for j in schedule} != expected:
        raise ValueError('Expected exactly the fixed32 jobs')
    receipts, sources = {}, {'comparison.json': digest(comparison_path),
        'comparison_plan.json': plan_sha, 'evaluation_started.json': digest(marker_path)}
    for job in schedule:
        key = identity(job)
        relative = 'receipts/' + key + '/harness_receipt.json'
        path = root / relative
        receipt = read_json(path)
        if (receipt.get('completed') is not True or receipt.get('job') != job
                or receipt.get('plan_sha256') != plan_sha or receipt.get('outer_labels_opened') is not False):
            raise ValueError('Missing or mismatched completed receipt: ' + key)
        expected_archive = plan['previous_archive_sha256'] if job['mode'] == 'previous_offline' else plan['archive_sha256']
        if receipt.get('archive_sha256') != expected_archive:
            raise ValueError('Receipt archive mismatch: ' + key)
        receipts[key] = receipt
        sources[relative] = digest(path)
    cases = comparison.get('cases') or []
    if [c['case'] for c in cases] != list(CASES):
        raise ValueError('Comparison lacks the fixed seven cases')
    outputs, seen = [], set()
    for case in cases:
        runs = []
        for row in case.get('runs', []):
            job = row['job']; key = identity(job)
            if key in seen or key not in receipts or job['case'] != case['case']:
                raise ValueError('Unexpected, duplicate or misplaced comparison run: ' + key)
            seen.add(key)
            receipt = receipts[key]
            if row.get('receipt_sha256') != sources['receipts/' + key + '/harness_receipt.json']:
                raise ValueError('Receipt changed after evaluation: ' + key)
            if (row.get('passed_pre_outer') is not receipt.get('passed')
                    or (row.get('passed') is True and
                        (receipt.get('passed') is not True or row.get('error') is not None))):
                raise ValueError('Failure state differs between completion and comparison: ' + key)
            directory = root / 'executors' / str(job['seed']) / 'runs' / job['mode'] / job['case']
            if Path(receipt['run_directory']).resolve() != directory.resolve():
                raise ValueError('Run directory escapes expected origin: ' + key)
            report, report_sha = sealed_artifact(directory, receipt, 'report.json')
            trials, trials_sha = sealed_artifact(directory, receipt, 'trials.json')
            report = report or {}
            if not isinstance(report, dict) or (trials is not None and not isinstance(trials, list)):
                raise ValueError('Invalid report/trials schema: ' + key)
            for filename, sha in (('report.json', report_sha), ('trials.json', trials_sha)):
                if sha is not None:
                    sources[str((directory / filename).relative_to(root))] = sha
            activity = row.get('activity') or {}
            selection = report.get('selection') or {}
            runs.append({'job': job, 'passed': row.get('passed') is True,
                'passed_pre_outer': row.get('passed_pre_outer') is True,
                'outer_metrics': row.get('outer_metrics') or {},
                'has_evaluation_error': row.get('error') is not None,
                'harness_returncode': receipt.get('returncode'),
                'has_harness_error': bool(receipt.get('error') or receipt.get('origin_error')),
                'technical_error_codes': (receipt.get('evidence') or {}).get('errors', []),
                'treatment_received': activity.get('treatment_received'),
                'counters': counter_summary(report, trials, activity),
                'selected_ancestry': selected_ancestry(report, trials or []),
                'selection_guard': selection.get('selection_guard'),
                'selection_guard_source': 'completed report.selection.selection_guard',
                'confirmation_assignment': (report.get('split') or {}).get('confirmation'),
                'refit_selection': selection.get('refit_selection'),
                'selection_guard_unavailable': 'selection_guard' not in selection,
                'report_sha256': report_sha, 'trials_sha256': trials_sha})
        index = {(r['job']['seed'], r['job']['mode']): r for r in runs}
        pairs = []
        if len(case.get('pairs', [])) != 2 or {p.get('seed') for p in case['pairs']} != set(SEEDS):
            raise ValueError('Missing fixed seed pair summaries')
        for pair in case['pairs']:
            seed = pair['seed']; off, on = index[(seed, 'offline')], index[(seed, 'adaptive')]
            available = pair.get('paired_quality_available') is True and off['passed'] and on['passed']
            gain = pair.get('utility_gain') if available else None
            if available and (not number(gain) or pair.get('outcome') not in {'better', 'worse', 'tie'}):
                raise ValueError('Invalid saved paired quality result')
            if available and (any(pair.get(k) is not True for k in (
                    'same_inner_split', 'same_first_builtin_prefix', 'live_treatment_received'))
                    or pair['outcome'] != ('better' if gain > 0 else 'worse' if gain < 0 else 'tie')):
                raise ValueError('Saved paired outcome contradicts its quality gates')
            pairs.append({'seed': seed, 'available': available,
                'offline_metric': off['outer_metrics'].get(case['metric']),
                'adaptive_metric': on['outer_metrics'].get(case['metric']),
                'offline_passed': off['passed'], 'adaptive_passed': on['passed'],
                'utility_gain': gain, 'outcome': pair['outcome'] if available else 'unavailable_or_failed',
                'same_inner_split': pair.get('same_inner_split'),
                'same_first_builtin_prefix': pair.get('same_first_builtin_prefix'),
                'live_treatment_received': pair.get('live_treatment_received')})
        previous = None
        if case['case'] in PREVIOUS_CASES:
            current, old = index[(SEEDS[0], 'offline')], index[(SEEDS[0], 'previous_offline')]
            saved = case.get('current_vs_previous_offline') or {}
            available = saved.get('quality_available') is True and current['passed'] and old['passed']
            gain = saved.get('utility_gain') if available else None
            if available and not number(gain):
                raise ValueError('Invalid saved previous-control difference')
            previous = {'seed': SEEDS[0], 'available': available,
                'previous_metric': old['outer_metrics'].get(case['metric']),
                'current_offline_metric': current['outer_metrics'].get(case['metric']),
                'utility_gain': gain, 'outcome': ('better' if gain > 0 else 'worse' if gain < 0 else 'tie')
                    if available else 'unavailable_or_failed', 'scope': saved.get('scope')}
        outputs.append({'case': case['case'], 'task_type': case['task_type'], 'metric': case['metric'],
                        'pairs': pairs, 'previous_control': previous, 'runs': runs})
    if seen != set(receipts):
        raise ValueError('Comparison omits some completed attempts')
    groups = {}
    for label, tasks in (('supervised_regression_classification', {'regression', 'classification'}),
                         ('unsupervised_clustering_anomaly', {'clustering', 'anomaly_detection'}),
                         ('ranking', {'ranking'})):
        selected = [c for c in outputs if c['task_type'] in tasks]
        counts = Counter(p['outcome'] for c in selected for p in c['pairs'])
        groups[label] = {'cases': [c['case'] for c in selected], 'pair_outcomes': dict(counts),
                         'raw_metric_averaging_performed': False}
    totals = {}
    total_keys = ('wall_seconds', 'primary_attempts', 'primary_successful', 'secondary_actual_fits',
        'secondary_cache_hits', 'refit_attempts', 'refit_successful', 'api_attempts', 'valid_api_responses',
        'observed_completion_tokens', 'output_budget_charged', 'calls_without_complete_usage', 'provider_failure_count')
    for mode in MODES:
        rows = [r for c in outputs for r in c['runs'] if r['job']['mode'] == mode]
        totals[mode] = {'runs': len(rows), 'passed': sum(r['passed'] for r in rows), 'fields': {}}
        for key in total_keys:
            values = [r['counters'][key] for r in rows if number(r['counters'][key])]
            totals[mode]['fields'][key] = {'sum_of_available': sum(values) if values else None,
                                          'available_runs': len(values), 'missing_runs': len(rows) - len(values)}
    return {'schema_version': 1, 'study_root': str(root), 'source_sha256': sources,
        'recipe_lineage_source': {'path': 'src/frankenml_search.py', 'module_sha256': LINEAGE_SOURCE_SHA256,
                                  'implementation': 'exact pure-function snapshot'},
        'comparison_passed': comparison.get('passed'), 'comparison_gates': comparison.get('gates'),
        'all_32_completed_before_labels': True, 'archive_sha256': plan['archive_sha256'],
        'cases': outputs, 'task_groups': groups, 'resource_totals': totals, 'limitations': LIMITATIONS}


def value(v):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.8g}'
    return str(v).replace('|', '\\|').replace('\n', ' ')


def markdown(summary):
    lines = ['V20 rev1: summary of sealed saved results.', '',
        '32 completed attempts; metrics copied from the finished comparison without rescoring.', '',
        '| Case | Metric | Seed | Offline | Live LLM | Utility gain | Outcome |',
        '|---|---|---:|---:|---:|---:|---|']
    for case in summary['cases']:
        for p in case['pairs']:
            def cell(key, passed):
                return value(p[key]) + (' (failed)' if not p[passed] else '')
            lines.append('| ' + ' | '.join([case['case'], case['metric'], str(p['seed']),
                cell('offline_metric', 'offline_passed'), cell('adaptive_metric', 'adaptive_passed'),
                value(p['utility_gain']), p['outcome']]) + ' |')
    lines += ['', 'Positive utility gain is better in the task’s own metric direction. Failed values, when retained, do not count as wins.', '',
        '| Previous-release control | Metric | Previous offline | Current offline | Utility gain | Outcome |',
        '|---|---|---:|---:|---:|---|']
    for case in summary['cases']:
        p = case['previous_control']
        if p:
            lines.append('| ' + ' | '.join(map(value, [case['case'], case['metric'], p['previous_metric'],
                p['current_offline_metric'], p['utility_gain'], p['outcome']])) + ' |')
    lines += ['', 'Pair outcome counts, without averaging metric scales:', '']
    for name, group in summary['task_groups'].items():
        lines.append('- ' + name + ': ' + ', '.join(f'{key}={count}' for key, count in sorted(group['pair_outcomes'].items())))
    lines += ['', '| Mode | Valid/attempted | Summed wall s | Primary fits | Secondary fits | Refit attempts | API attempts/valid responses |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode, totals in summary['resource_totals'].items():
        def total(key):
            field = totals['fields'][key]
            return value(field['sum_of_available']) + (f" [{field['missing_runs']} missing]" if field['missing_runs'] else '')
        lines.append('| ' + ' | '.join([mode, f"{totals['passed']}/{totals['runs']}", total('wall_seconds'),
            total('primary_attempts'), total('secondary_actual_fits'), total('refit_attempts'),
            total('api_attempts') + '/' + total('valid_api_responses')]) + ' |')
    lines += ['', '| Live case | Seed | Selected LLM ancestry weight | Selected current-code weight | Internal final guard |',
        '|---|---:|---:|---:|---|']
    for case in summary['cases']:
        for row in case['runs']:
            if row['job']['mode'] != 'adaptive':
                continue
            ancestry, guard = row['selected_ancestry'], row['selection_guard'] or {}
            decision = guard.get('decision') or {}
            guard_text = ('unavailable' if not guard else str(guard.get('kind', 'unknown'))
                + (f": accepted={decision.get('accepted')}; {decision.get('reason', '')}" if decision else
                   '; structural selection rule, no confirmation decision'))
            lines.append('| ' + ' | '.join(map(value, [case['case'], row['job']['seed'],
                ancestry['llm_ancestry_weight'], ancestry['current_code_weight'], guard_text])) + ' |')
    failures = [r for c in summary['cases'] for r in c['runs'] if not r['passed']]
    lines += ['', f"Technical/evaluation failures: {len(failures)}/32."]
    if failures:
        lines.append('')
        for row in failures:
            lines.append('- ' + identity(row['job']) + ': returncode=' + value(row['harness_returncode'])
                + '; evaluation_error=' + str(row['has_evaluation_error']) + '; codes='
                + value(', '.join(map(str, row['technical_error_codes']))))
    lines += ['', 'The JSON contains exact guard receipts, per-run resources, unresolved ancestry, source hashes and refit status.', '']
    lines += ['- ' + text for text in summary['limitations']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.study_root.resolve()
    destinations = [root / 'post_evaluation_summary.json', root / 'POST_EVALUATION_SUMMARY.md']
    if any(path.exists() for path in destinations):
        raise FileExistsError('Summary outputs already exist; never overwrite prior evidence')
    result = build_summary(root)
    result['summarizer_sha256'] = digest(__file__)
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    prose = markdown(result)
    with destinations[0].open('x', encoding='utf-8') as stream:
        stream.write(encoded)
    with destinations[1].open('x', encoding='utf-8') as stream:
        stream.write(prose)
    print(json.dumps({'summary_json': str(destinations[0]), 'summary_markdown': str(destinations[1]),
                      'metrics_recomputed': False, 'labels_or_predictions_loaded': False}))


if __name__ == '__main__':
    main()
