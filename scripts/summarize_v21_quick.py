#!/usr/bin/env python3
"""Summarize saved quick18 JSON only; never load data, predictions or evaluators.

Before comparison.json exists, report progress without quality numbers. Once
evaluation is published, bind its rows to all 18 final receipt/evidence hashes.
This reader does not rerun the executor or its complete artifact validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

CASES = ('original_regression', 'original_classification_shift',
         'banknote_authentication', 'grid_stability')
CORE = ('optuna_llm', 'optuna_offline', 'flaml', 'lightautoml')
OLD = 'previous_v19rev1_offline'
LABELS = {'optuna_llm': 'Агент + LLM', 'optuna_offline': 'Агент без LLM',
          'flaml': 'FLAML', 'lightautoml': 'LAMA restricted', OLD: 'v19 rev1 без LLM'}


def load(path, sources):
    path = Path(path)
    if path.suffix != '.json' or path.is_symlink():
        raise ValueError('Only ordinary saved JSON files are read')
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + path.name)
    sources[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
    return value


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def safe_text(value, limit=700):
    text = re.sub(r'\b(?:oc_sk_|sk-)[A-Za-z0-9_-]+', '[REDACTED]', str(value))
    text = re.sub(r'(?i)(bearer\s+)[^\s,;]+', r'\1[REDACTED]', text)
    return text[:limit]


def backend_diagnostics(directory, receipt, saved, sources):
    """Read only receipt-bound backend JSON; retain malformed saved failures."""
    bound = {}
    for relative in ('backend/result.json', 'backend/harness_receipt.json'):
        path = directory / relative
        expected = receipt.get('artifact_sha256', {}).get(relative)
        if not path.exists() and expected is None:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing ordinary sealed backend JSON: ' + relative)
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected != actual:
            raise ValueError('Backend JSON differs from receipt hash: ' + relative)
        sources[str(path.resolve())] = actual
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('Backend JSON is not an object')
        except (ValueError, UnicodeError) as exc:
            value = {'saved_json_read_error': safe_text(exc)}
        bound[relative] = value
    result = bound.get('backend/result.json', {})
    adapter = bound.get('backend/harness_receipt.json', {})
    result_sha = sources.get(str((directory / 'backend/result.json').resolve()))
    if adapter.get('result_sha256') is not None and adapter['result_sha256'] != result_sha:
        raise ValueError('Backend receipt does not bind its saved result JSON')
    embedded = saved.get('backend_result')
    if embedded and result and 'saved_json_read_error' not in result and embedded != result:
        raise ValueError('Evidence backend result differs from saved result JSON')
    failure = result.get('failure') or (embedded or {}).get('failure') or {}
    return {'status': result.get('status'),
        'failure': {key: safe_text(failure[key]) for key in ('stage', 'type', 'message') if key in failure},
        'saved_json_read_error': result.get('saved_json_read_error'),
        'adapter_result_read_error': {key: safe_text(value) for key, value in
            (adapter.get('result_read_error') or {}).items() if key in {'type', 'message'}},
        'result_sha256': result_sha,
        'scope': 'Original backend failure is separate from any later missing-output/audit error.'}


def activity_summary(saved, receipt):
    activity = saved.get('activity') or {}
    usage = activity.get('llm_usage') or {}
    audit = saved.get('llm_audit') or {}
    provenance = activity.get('selected_llm_provenance') or {}
    tuner = activity.get('parameter_tuning') or {}
    backend = saved.get('backend_result') or {}
    resource = receipt.get('resource_usage') or {}
    checks = receipt.get('checks') or {}
    refit_success = activity.get('refits_successful')
    if refit_success is None and isinstance(backend.get('observed_refit'), list):
        refit_success = sum(r.get('completed') is True for r in backend['observed_refit'])
    elif refit_success is None and backend.get('refit_invocations') == 0:
        refit_success = 0
    finished = [item for item in activity.get('stopping_evidence', [])
                if item.get('event') == 'finished']
    last_finished = finished[-1] if finished else {}
    return {
        'execution_seconds': resource.get('supervised_wall_seconds'),
        'wall_seconds_including_audit': receipt.get('wall_seconds_including_audit'),
        'engine_finished_elapsed_seconds': last_finished.get('elapsed_seconds'),
        'engine_finished_remaining_seconds': last_finished.get('remaining_seconds'),
        'explicit_search_exhausted_event': any(item.get('event') == 'search_exhausted'
                                               for item in activity.get('stopping_evidence', [])),
        'primary_attempts': activity.get('primary_attempts'),
        'primary_successful': activity.get('primary_successful'),
        'secondary_fits': activity.get('secondary_fits'),
        'refits_attempted': activity.get('refits', backend.get('refit_invocations')),
        'refits_successful': refit_success,
        'full_refit_complete': checks.get('full_refit_complete', backend.get('full_refit')),
        'backend_logged_search_trials': backend.get('search_logged_trials'),
        'assigned_live': activity.get('assigned_live'),
        'effective_live': activity.get('effective_live'),
        'effective_llm_disabled_reason': activity.get('effective_llm_disabled_reason'),
        'treatment_received': activity.get('treatment_received'),
        'provider_success_observed': activity.get('provider_success_observed'),
        'api_attempts': usage.get('calls_attempted', usage.get('calls')),
        'http_successes': usage.get('http_successful_calls'),
        'schema_valid_responses': usage.get('successful_calls'),
        'audited_real_responses': audit.get('real_responses'),
        'direct_llm_trained_trials': audit.get('trained_llm_trials'),
        'direct_llm_selected_weight': provenance.get('direct_llm_weight'),
        'any_llm_provenance_selected_weight': provenance.get('any_llm_provenance_weight'),
        'verified_llm_code_selected_weight': provenance.get('verified_llm_code_weight'),
        'optuna': {key: tuner.get(key) for key in ('optimizer', 'sampler', 'asked', 'observed',
            'failed_or_discarded', 'duplicate_or_invalid_asks', 'warm_started', 'pending',
            'study_count', 'startup_random_trials_per_study', 'last_status')},
        'optuna_actual_sampling_phase_counts': None,
        'optuna_phase_limitation': 'Summary diagnostics do not enumerate startup/TPE proposals; configured TPESampler is not proof of adaptive TPE sampling.',
        'failure_details': [safe_text(receipt.get('error'))] if receipt.get('error') else [],
        'provider_failures': [{key: safe_text(item.get(key)) if key == 'error' else item.get(key)
                               for key in ('call', 'status', 'error')}
                              for item in audit.get('provider_failures', [])],
        'failed_trial_count': len(saved.get('trial_failures', [])),
    }


def summarize(root):
    root = Path(root).resolve()
    sources = {}
    plan_path = root / 'comparison_plan.json'
    plan = load(plan_path, sources)
    plan_sha = sources[str(plan_path)]
    expected = {(case, arm) for case in CASES for arm in CORE}
    expected |= {(case, OLD) for case in CASES[:2]}
    jobs = plan.get('schedule', [])
    if (plan.get('profile') != 'quick' or plan.get('scope') != 'quick'
            or plan.get('settings', {}).get('seconds') != 300
            or plan.get('attempt_count') != 18 or len(jobs) != 18
            or {(j.get('case'), j.get('arm')) for j in jobs} != expected):
        raise ValueError('Expected the sealed quick300s four-case / 18-attempt plan')
    rows, invalid = [], []
    for job in jobs:
        directory = root / 'runs' / job['arm'] / job['case']
        path = directory / 'harness_receipt.json'
        row = {'case': job['case'], 'arm': job['arm'], 'status': 'PENDING',
               'passed_pre_outer': None, 'quality_passed': None, 'metric_value': None,
               'failed_checks': [], 'activity': {}}
        if path.is_file():
            try:
                receipt = load(path, sources)
                checks = receipt.get('checks')
                if (receipt.get('completed') is not True or receipt.get('job') != job
                        or receipt.get('plan_sha256') != plan_sha
                        or receipt.get('outer_labels_opened') is not False
                        or receipt.get('retry_or_fallback') is not False
                        or not isinstance(checks, dict) or not checks
                        or not all(type(v) is bool for v in checks.values())
                        or receipt.get('passed') != all(checks.values())):
                    raise ValueError('Final receipt identity/checks failed')
                evidence_path = directory / 'evidence.json'
                evidence = load(evidence_path, sources)
                if receipt.get('artifact_sha256', {}).get('evidence.json') != sources[str(evidence_path)]:
                    raise ValueError('Saved evidence differs from receipt hash')
                row.update(status='PASS' if receipt['passed'] else 'FAIL',
                    passed_pre_outer=receipt['passed'], receipt_sha256=sources[str(path)],
                    failed_checks=[k for k,v in checks.items() if not v],
                    activity=activity_summary(evidence, receipt))
                if job['arm'] in {'flaml', 'lightautoml'}:
                    row['backend_diagnostics'] = backend_diagnostics(directory, receipt, evidence, sources)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                row.update(status='INVALID_JSON_RECEIPT', error=safe_text(exc))
                invalid.append({'case': job['case'], 'arm': job['arm'], 'error': safe_text(exc)})
        elif (directory / 'attempt_started.json').is_file():
            row['status'] = 'STARTED_NO_FINAL_RECEIPT'
        rows.append(row)
    complete = sum(r['status'] in {'PASS', 'FAIL'} for r in rows)
    comparison_path = root / 'comparison.json'
    quality_ready = comparison_path.is_file() and complete == 18 and not invalid
    comparisons = []
    if quality_ready:
        comparison = load(comparison_path, sources)
        if (comparison.get('plan_sha256') != plan_sha
                or comparison.get('all_cohort_attempts_completed_before_labels') is not True
                or comparison.get('attempt_count') != 18 or comparison.get('completed_attempts') != 18
                or comparison.get('profile') != 'quick' or comparison.get('scope') != 'quick'
                or comparison.get('settings') != plan['settings']):
            raise ValueError('Published comparison is not this complete quick plan')
        cases = comparison.get('cases', [])
        if len(cases) != 4 or {c.get('case') for c in cases} != set(CASES):
            raise ValueError('Published comparison lacks the four exact cases')
        indexed = {(r['case'], r['arm']): r for r in rows}
        for case in cases:
            name, metric = case['case'], case.get('metric')
            arms = CORE + ((OLD,) if name in CASES[:2] else ())
            if metric not in {'rmse', 'macro_f1'} or set(case.get('arms', {})) != set(arms):
                raise ValueError('Unexpected case metric or arm set')
            for arm, result in case['arms'].items():
                row = indexed[name, arm]
                if (result.get('receipt_sha256') != row['receipt_sha256']
                        or result.get('passed_pre_outer') is not row['passed_pre_outer']):
                    raise ValueError('Comparison row is not bound to its saved receipt')
                value = result.get('outer_metrics', {}).get(metric)
                if result.get('passed') is True and not finite(value):
                    raise ValueError('Successful comparison row has no finite metric')
                row.update(metric=metric, quality_passed=result.get('passed') is True,
                    metric_value=value if result.get('passed') is True else None,
                    evaluation_error=safe_text(result['error']) if result.get('error') else None)
            comparisons.append({'case': name, 'metric': metric,
                'llm_vs_offline': case.get('llm_vs_offline'),
                'assigned_live_vs_offline': case.get('assigned_live_vs_offline')})
    return {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'EVALUATED' if quality_ready else 'WAITING_FOR_EVALUATION',
        'quality_available': quality_ready, 'completed_attempts': complete, 'required_attempts': 18,
        'technical_passed': sum(r['status'] == 'PASS' for r in rows),
        'technical_failed': sum(r['status'] == 'FAIL' for r in rows),
        'invalid_receipts': invalid, 'settings': plan['settings'], 'archives': plan.get('archives'),
        'rows': rows, 'comparisons': comparisons, 'sources_sha256': sources,
        'limits': [
            'Reads saved JSON only; no datasets, predictions, evaluator arrays, model files or API calls.',
            'Checks JSON provenance only; full artifact/resource checks remain those of the frozen executor.',
            '300 seconds is a ceiling including startup, training, API and final prediction, not three-hour quality.',
            'Missing counts are unknown, never silently zero. Backend trial and fit counts have different meanings.',
            'LLM response, trained proposal and selected ancestry are separate; ancestry does not prove causal improvement.',
            'Optuna startup is per locked study and includes valid warm starts; ask count alone does not prove TPE adaptation.',
            'Restricted LightAutoML trees retain validation-trained models without a supported full-data refit; not unrestricted AutoML/SOTA.',
            'Old v19 controls may use different inner splits/policy/memory hints. Original tasks are exposed development diagnostics.',
            'No averaging of different metrics, significance, Grandmaster or Boosters score claims.',
            'Runtime source/native inventory excludes bytecode caches; sandbox/legacy cache execution is not fully sealed.',
        ]}


def number(value, digits=3):
    return f'{value:.{digits}f}' if finite(value) else '—'


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def markdown(summary):
    lines = ['# V21: короткое сравнение', '',
        f"Завершено {summary['completed_attempts']}/18; технически PASS {summary['technical_passed']}, FAIL {summary['technical_failed']}.", '']
    if not summary['quality_available']:
        lines += ['Внешнее качество ещё не опубликовано либо полный JSON-барьер не подтверждён. Числа качества не выводятся.', '']
    else:
        lines += ['Качество из единожды опубликованной оценки; без повторного вычисления метрик.', '',
            '| Задача | Метрика | Агент + LLM | Агент без LLM | FLAML | LAMA restricted | v19 rev1 без LLM |',
            '|---|---|---:|---:|---:|---:|---:|']
        for name in CASES:
            values = {r['arm']: r for r in summary['rows'] if r['case'] == name}
            metric = values[CORE[0]]['metric']
            scores = [number(values[a]['metric_value'], 6) if a in values else 'не запланирован' for a in (*CORE, OLD)]
            lines.append('| ' + ' | '.join(map(cell, [name, metric + (' ↓' if metric == 'rmse' else ' ↑'), *scores])) + ' |')
        lines += ['', 'LLM-сравнение считается полученным только при сохранённом ответе провайдера; назначенная, но отключённая LLM показана отдельно.', '']
        for comparison in summary['comparisons']:
            value = comparison.get('llm_vs_offline') or {}
            lines.append(f"- {comparison['case']}: {cell(value.get('outcome', 'unknown'))}; ответ провайдера: {value.get('provider_success_observed', 'unknown')}.")
        lines.append('')
    lines += ['Технический статус и фактическое исполнение:', '',
        '| Задача | Ветка | Статус | Исполнение, с | Primary ok/all | Refit ok/all | Полный refit |',
        '|---|---|---|---:|---:|---:|---|']
    for row in summary['rows']:
        a = row['activity']
        ratio = lambda yes, all_: f'{yes if yes is not None else "—"}/{all_ if all_ is not None else "—"}'
        lines.append('| ' + ' | '.join(map(cell, [row['case'], LABELS[row['arm']], row['status'],
            number(a.get('execution_seconds'), 1), ratio(a.get('primary_successful'), a.get('primary_attempts')),
            ratio(a.get('refits_successful'), a.get('refits_attempted')), a.get('full_refit_complete', '—')])) + ' |')
    lines += ['', 'Действия агента (не доказательство их полезности):', '',
        '| Задача | LLM ответы valid/HTTP/attempts | Direct LLM fits | Вес direct / любой LLM | Optuna asks/observed off; on | Startup порог/study off; on |',
        '|---|---:|---:|---:|---:|---:|']
    disabled = []
    for name in CASES:
        rows = {r['arm']: r['activity'] for r in summary['rows'] if r['case'] == name}
        a = rows['optuna_llm']
        show = lambda v: '—' if v is None else str(v)
        counts = '/'.join(show(a.get(k)) for k in ('schema_valid_responses', 'http_successes', 'api_attempts'))
        opts = [rows[arm].get('optuna', {}) for arm in ('optuna_offline', 'optuna_llm')]
        lines.append('| ' + ' | '.join(map(cell, [name, counts, show(a.get('direct_llm_trained_trials')),
            number(a.get('direct_llm_selected_weight')) + ' / ' + number(a.get('any_llm_provenance_selected_weight')),
            '; '.join(show(t.get('asked')) + '/' + show(t.get('observed')) for t in opts),
            '; '.join(show(t.get('startup_random_trials_per_study')) for t in opts)])) + ' |')
        if a.get('effective_llm_disabled_reason'):
            disabled.append(f"- LLM {name} отключена: {cell(a['effective_llm_disabled_reason'])}.")
    if disabled:
        lines += ['', *disabled]
    budget_notes = []
    for row in summary['rows']:
        if row['arm'] not in {'optuna_offline', 'optuna_llm'}:
            continue
        a, name = row['activity'], row['case'] + '/' + row['arm']
        t = a.get('optuna', {})
        if finite(a.get('engine_finished_elapsed_seconds')):
            budget_notes.append(f"- {name}: finished на {number(a['engine_finished_elapsed_seconds'], 1)} с; "
                f"сохранённый остаток {number(a.get('engine_finished_remaining_seconds'), 1)} с; "
                f"primary {a.get('primary_attempts', '—')}. Причина остановки из этих чисел не выводится.")
        if t.get('asked') == 0:
            budget_notes.append(f'- {name}: Optuna asks=0; исполнение предложений Optuna не подтверждено.')
        elif (all(type(t.get(k)) is int and t[k] >= 0 for k in ('observed', 'warm_started'))
                and type(t.get('startup_random_trials_per_study')) is int
                and t['observed'] + t['warm_started'] < t['startup_random_trials_per_study']):
            budget_notes.append(f"- {name}: observed={t['observed']}, warm_started={t['warm_started']}; "
                f"их общая сумма ниже startup-порога {t['startup_random_trials_per_study']} на study. "
                'Выход в адаптивный TPE не подтверждён.')
    if budget_notes:
        lines += ['', 'Использование бюджета по сохранённым событиям:', '', *budget_notes]
    failures = []
    for row in summary['rows']:
        backend = row.get('backend_diagnostics') or {}
        failure = backend.get('failure') or {}
        if failure:
            failures.append(f"- {row['case']}/{row['arm']}, первичная ошибка backend: "
                f"stage={cell(failure.get('stage', 'unknown'))}; {cell(failure.get('type', 'unknown'))}: "
                f"{cell(failure.get('message', 'unknown'))}")
        if backend.get('saved_json_read_error') or backend.get('adapter_result_read_error'):
            failures.append(f"- {row['case']}/{row['arm']}, чтение сохранённого backend result: "
                f"{cell(backend.get('saved_json_read_error') or backend.get('adapter_result_read_error'))}")
        if row.get('failed_checks') or row.get('error') or row.get('evaluation_error'):
            detail = ', '.join(row['failed_checks']) or row.get('error') or row.get('evaluation_error')
            failures.append(f"- {row['case']}/{row['arm']}: {cell(detail)}")
        for error in row['activity'].get('failure_details', []):
            failures.append(f"- {row['case']}/{row['arm']}: {cell(error)}")
        for error in row['activity'].get('provider_failures', []):
            failures.append(f"- {row['case']}/{row['arm']}, API {error.get('call')}: {cell(error.get('status'))}; {cell(error.get('error'))}")
    if failures:
        lines += ['', 'Сохранённые ошибки:', '', *failures]
    lines += ['', 'Пропуски обозначают неизвестные значения. Число Optuna asks не доказывает выход из случайного startup: порог действует отдельно в каждой study. Веса происхождения пересекаются и не складываются.', '',
        'LAMA ограничен фиксированными деревьями и не делает полного refit. Старый v19 — диагностический контроль с возможными отличиями split/policy. Исходные задачи ранее раскрыты. 300 секунд — потолок пилота; метрики разных шкал не усредняются. Это не подтверждение SOTA или баллов Boosters.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    result = summarize(args.root)
    rendered = markdown(result)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, text in [('quick_summary.json', json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'),
                           ('quick_summary.md', rendered)]:
            destination = args.output_dir / name
            temp = destination.with_suffix(destination.suffix + '.tmp')
            temp.write_text(text, encoding='utf-8')
            temp.replace(destination)
    print(rendered)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
