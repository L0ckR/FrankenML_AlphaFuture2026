#!/usr/bin/env python3
"""Collect immutable benchmark results and compact error evidence, without fitting."""
from pathlib import Path
import collections
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    base = ROOT / 'experiments/v12_holdout'
    freeze = read(base / 'freeze.json')
    summary = {'freeze': freeze, 'results': {}, 'errors': [], 'source_matches_freeze': all(
        hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == sha
        for p, sha in freeze['source_sha256'].items())}
    for version, output in [('v11', base/'v11'), ('v12', base/'v12'),
                            ('development_v12', ROOT/'experiments/v12_research/development')]:
        summary['results'][version] = {}
        for result_path in sorted((output/'results').glob('*/result.json')):
            result = read(result_path)
            name, report = result['case'], result['report']
            directory = Path(report.get('run_directory', '/nonexistent'))
            records = {kind: read(directory/f'{kind}.json') or [] for kind in ('trials', 'refits')}
            audit = result_path.parent / 'audit'
            audit.mkdir(exist_ok=True)
            for filename in ('trials.json', 'refits.json', 'selection.json', 'profile.json',
                             'config.json', 'events.jsonl', 'split.npz'):
                if (directory/filename).is_file():
                    shutil.copy2(directory/filename, audit/filename)
            row = {k: result[k] for k in ('passed', 'outer_metrics', 'wall_seconds', 'archive_sha256',
                                          'checks', 'evaluation_error', 'train_prior_metrics')}
            row['family_counts'] = dict(collections.Counter(
                r['candidate']['family'] for r in records['trials'] if r['status'] == 'ok'))
            row['execution_counts'] = {kind: {'attempted': len(items),
                'successful': sum(r['status'] == 'ok' for r in items)} for kind, items in records.items()}
            row['selected_models'] = report.get('selection', {})
            row['peak_worker_rss_mb'] = report.get('peak_worker_rss_mb')
            summary['results'][version][name] = row
            for kind, items in records.items():
                for record in items:
                    if record['status'] != 'ok':
                        summary['errors'].append({'version': version, 'case': name, 'kind': kind,
                            'trial_id': record['trial_id'], 'candidate': record['candidate'],
                            'status': record['status'], 'error': record.get('error'),
                            'execution': record.get('execution')})
            if not result['passed']:
                launch = output/'runs'/name/'launch.log'
                summary['errors'].append({'version': version, 'case': name, 'kind': 'task',
                    'failed_checks': [k for k,v in result['checks'].items() if not v],
                    'evaluation_error': result['evaluation_error'],
                    'launch_tail': launch.read_text()[-6000:] if launch.is_file() else ''})
    summary['complete'] = all(set(summary['results'][v]) == set(freeze['cases']) for v in ('v11', 'v12'))
    (base/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({'complete': summary['complete'], 'source_matches_freeze': summary['source_matches_freeze'],
                      'cases': {v:len(rows) for v,rows in summary['results'].items()},
                      'errors': len(summary['errors'])}))


if __name__ == '__main__':
    main()
