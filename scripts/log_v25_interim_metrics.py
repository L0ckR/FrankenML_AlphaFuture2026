"""External checkpoint observer, explicitly authorized separately from final scoring.

Never writes to an agent directory or sends metrics to a training process.
The final frozen comparison and its raw receipts remain authoritative and unchanged.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

MAX_CSV_BYTES = 128 * 1024 * 1024
MAX_WATCH_SECONDS = 4.5 * 3600


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def require(value, message):
    if not value:
        raise ValueError(message)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.observer_', delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, 'Immutable observer snapshot changed')
        return
    # Single observer lock protects creation; publish only a complete file.
    atomic(path, data)


def stable_snapshot(task, state_path):
    """Read complete CSV inode and require a stable, matching provenance record."""
    task, state_path = Path(task).resolve(), Path(state_path)
    before = state_path.read_bytes()
    require(len(before) <= 1048576, 'Oversized submission state')
    state = json.loads(before)
    output = task / 'submission.csv'
    with output.open('rb') as f:
        data = f.read(MAX_CSV_BYTES + 1)
    after = state_path.read_bytes()
    require(before == after, 'Publication changed while reading; retry later')
    require(len(data) <= MAX_CSV_BYTES, 'Oversized submission CSV')
    require(state.get('state_sha256') == digest(canonical({k: v for k, v in state.items() if k != 'state_sha256'})),
            'Submission state checksum mismatch')
    require(state.get('schema_version') == 1 and state.get('run_id') == state_path.parent.name,
            'Submission run identity mismatch')
    require(state.get('task_path') == str(task / 'task.md') and state.get('output_path') == str(output)
            and state.get('artifact_path') == str(output), 'Submission path mismatch')
    require(state.get('task_sha256') == file_sha(task / 'task.md'), 'Task identity changed')
    require(state.get('trained_prediction') is True and state.get('source') in
            {'selected_validation_models', 'full_data_refit'}, 'No trained published checkpoint')
    require(state.get('csv_sha256') == digest(data) and state.get('csv_bytes') == len(data),
            'CSV and provenance differ; retry later')
    members = state.get('members')
    require(isinstance(members, list) and 0 < len(members) <= 5, 'Missing selected model evidence')
    weights, seen, refits = [], set(), 0
    for member in members:
        trial = member.get('trial_id')
        require(isinstance(trial, str) and '/' not in trial and '\\' not in trial and trial not in seen,
                'Invalid selected trial identity')
        seen.add(trial)
        full = member.get('full_data_refit') is True
        evidence_id = ('refit_' if full else '') + trial
        evidence_path = state_path.parent / ('refits' if full else 'trials') / evidence_id / 'evidence.json'
        evidence_bytes = evidence_path.read_bytes()
        require(digest(evidence_bytes) == member.get('fit_evidence_sha256'), 'Selected fit evidence hash changed')
        evidence = json.loads(evidence_bytes)
        require(evidence.get('trial_id') == evidence_id and evidence.get('status') == 'ok'
                and evidence.get('training_completed') is True
                and (evidence.get('split_hash') == 'full_training') == full, 'Selected fit evidence invalid')
        weight = member.get('weight')
        require(type(weight) in (int, float) and math.isfinite(weight) and weight > 0, 'Invalid model weight')
        weights.append(weight)
        refits += int(full)
    require(abs(sum(weights) - 1.) < 1e-7 and state.get('refits_successful') == refits
            and state.get('full_refit_complete') is (refits == len(members)), 'Refit provenance inconsistent')
    return data, state, before


class Observer:
    def __init__(self, protocol, plan, scoring):
        self.protocol = Path(protocol).resolve()
        self.root = self.protocol.parent
        self.output = self.root / 'interim_metrics'
        self.plan, self.scoring = plan, scoring
        self.plan_sha = file_sha(self.protocol)
        self.amendment = self.root / 'interim_evaluation_amendment.json'
        amendment = read_json(self.amendment)
        require(amendment.get('plan_sha256') == self.plan_sha
                and amendment.get('all_eight_completed_before_first_external_evaluation') is False
                and amendment.get('metrics_returned_to_training_agents') is False
                and bool(amendment.get('authorization')), 'Explicit matching external-evaluation amendment required')
        self.amendment_sha = file_sha(self.amendment)
        self.output.mkdir(exist_ok=True)
        self.case_cache, self.score_cache, self.last = {}, {}, {}
        self.script_sha = file_sha(__file__)
        log = self.output / 'metrics.jsonl'
        if log.exists():
            for line in log.read_text().splitlines():
                row = json.loads(line)
                require(row.get('plan_sha256') == self.plan_sha, 'Observer log belongs to another protocol')
                self.last[row['job_id']] = row['transition_sha256']

    def case_data(self, name):
        if name not in self.case_cache:
            import numpy as np
            import pandas as pd
            case = self.plan['cases'][name]
            for relative, expected in case['input_sha256'].items():
                require(file_sha(Path(case['path']) / relative) == expected, 'Sealed public input changed: ' + relative)
            data = Path(case['evaluator_path']).read_bytes()
            require(digest(data) == case['evaluator_sha256'], 'Evaluator hash changed')
            with np.load(io.BytesIO(data), allow_pickle=False) as labels:
                truth, ids = labels['y_true'].copy(), labels['row_ids'].astype(str).copy()
            train = pd.read_csv(Path(case['path']) / 'data/train.csv')
            self.case_cache[name] = truth, ids, train
        return self.case_cache[name]

    def score(self, name, snapshot, csv_sha):
        import numpy as np
        key = name, csv_sha
        if key not in self.score_cache:
            case = self.plan['cases'][name]
            pred, test, _, columns = self.scoring.prediction_frame(snapshot, case)
            truth, ids, train = self.case_data(name)
            require(np.array_equal(test[case['metadata']['id_columns'][0]].astype(str).to_numpy(), ids),
                    'External evaluator IDs differ; no reordering allowed')
            values = self.scoring.metric_values(case['metadata'], truth, pred[columns].to_numpy(), train, test)
            require(values and all(math.isfinite(float(v)) for v in values.values()), 'Nonfinite observer metrics')
            self.score_cache[key] = {k: float(v) for k, v in values.items()}
        return self.score_cache[key]

    def observe(self, job):
        job_id = job['arm'] + '/' + job['case']
        folder = self.root / 'runs' / job_id
        task, receipt_path = folder / 'task', folder / 'harness_receipt.json'
        row = {'job_id': job_id, 'arm': job['arm'], 'case': job['case'], 'observed_utc': utc(),
            'plan_sha256': self.plan_sha, 'amendment_sha256': self.amendment_sha,
            'observer_script_sha256': self.script_sha, 'metric': self.plan['cases'][job['case']]['metadata']['metric'],
            'status': 'waiting' if not folder.exists() else 'running', 'completed': False,
            'raw_technical_pass': None, 'raw_failed_checks': [], 'receipt_sha256': None,
            'prediction_sha256': None, 'submission_state_sha256': None, 'full_refit_complete': None,
            'metrics': None, 'metric_status': 'no_published_checkpoint', 'final_snapshot_processed': False,
            'all_eight_completed_before_first_external_evaluation': False,
            'scope': 'External artifact diagnostics; no training feedback, checkpoint selection or raw audit override.'}
        receipt = None
        try:
            if receipt_path.exists():
                receipt_bytes = receipt_path.read_bytes()
                receipt = json.loads(receipt_bytes)
                require(receipt.get('completed') is True and receipt.get('plan_sha256') == self.plan_sha
                        and receipt.get('job') == job, 'Final receipt identity mismatch')
                require(receipt.get('prediction_path') == str(task / 'submission.csv'), 'Receipt prediction path differs')
                row.update(completed=True, status='completed', receipt_sha256=digest(receipt_bytes),
                    raw_technical_pass=receipt.get('passed'),
                    raw_failed_checks=sorted(k for k, v in receipt.get('checks', {}).items() if v is not True),
                    raw_error=receipt.get('error'))
            states = list((task / 'frankenml_runs').glob('*/submission_state.json'))
            if not states:
                if receipt is not None and not receipt.get('prediction_sha256'):
                    row.update(metric_status='final_no_prediction', final_snapshot_processed=True)
                return row
            require(len(states) == 1, 'Ambiguous current run; do not choose a checkpoint by score')
            data, state, state_bytes = stable_snapshot(task, states[0])
            sha = digest(data)
            if receipt is not None:
                require(receipt.get('prediction_sha256') == sha, 'Final receipt prediction hash mismatch')
            snapshot = self.output / 'snapshots' / job['arm'] / job['case'] / (sha + '.csv')
            immutable(snapshot, data)
            state_snapshot = snapshot.with_name(sha + '_' + state['state_sha256'] + '.state.json')
            immutable(state_snapshot, state_bytes)
            row.update(prediction_sha256=sha, snapshot_path=str(snapshot),
                submission_state_sha256=state['state_sha256'], submission_state_file_sha256=digest(state_bytes),
                state_snapshot_path=str(state_snapshot), run_id=state['run_id'], source=state['source'],
                full_refit_complete=state['full_refit_complete'], selected_members=state['members'],
                evaluator_sha256=self.plan['cases'][job['case']]['evaluator_sha256'])
            row['metrics'] = self.score(job['case'], snapshot, sha)
            row['metric_status'] = 'scored_final_artifact' if receipt is not None else 'scored_interim_checkpoint'
            row['final_snapshot_processed'] = receipt is not None
        except (OSError, ValueError, TypeError, KeyError) as exc:
            row.update(metric_status='retry_later_invalid_or_changing_artifact',
                       diagnostic_error=type(exc).__name__ + ': ' + str(exc)[:500])
        return row

    def tick(self):
        require(file_sha(self.protocol) == self.plan_sha and file_sha(self.amendment) == self.amendment_sha,
                'Protocol or observer amendment changed')
        rows = [self.observe(job) for job in self.plan['schedule']]
        with (self.output / 'metrics.jsonl').open('a', encoding='utf-8') as log:
            for row in rows:
                identity = {k: row.get(k) for k in ('status', 'completed', 'receipt_sha256', 'prediction_sha256',
                    'submission_state_sha256', 'metric_status', 'raw_technical_pass', 'raw_failed_checks', 'diagnostic_error')}
                transition = digest(canonical(identity))
                row['transition_sha256'] = transition
                if self.last.get(row['job_id']) != transition:
                    log.write(canonical(row).decode() + '\n')
                    self.last[row['job_id']] = transition
            log.flush()
            os.fsync(log.fileno())
        result = {'schema_version': 1, 'observed_utc': utc(), 'plan_sha256': self.plan_sha,
            'amendment_sha256': self.amendment_sha, 'observer_script_sha256': self.script_sha,
            'completed_receipts': sum(r['completed'] for r in rows), 'attempt_count': len(rows),
            'all_final_snapshots_processed': all(r['final_snapshot_processed'] for r in rows),
            'all_eight_completed_before_first_external_evaluation': False, 'rows': rows}
        atomic(self.output / 'latest.json', canonical(result) + b'\n')
        stream = io.StringIO(newline='')
        columns = ['arm', 'case', 'status', 'raw_technical_pass', 'raw_failed_checks', 'metric_status',
                   'metric', 'value', 'full_refit_complete', 'prediction_sha256', 'observed_utc']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row.get(k) for k in columns},
                'raw_failed_checks': '|'.join(row['raw_failed_checks']),
                'value': (row['metrics'] or {}).get(row['metric'])})
        atomic(self.output / 'latest.csv', stream.getvalue().encode())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=120.)
    args = parser.parse_args()
    require(math.isfinite(args.interval) and args.interval >= 10, 'Interval must be at least ten seconds')
    os.nice(19)
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    protocol = args.protocol.resolve()
    amendment = read_json(protocol.parent / 'interim_evaluation_amendment.json')
    require(amendment.get('plan_sha256') == file_sha(protocol), 'Missing matching amendment')
    output = protocol.parent / 'interim_metrics'
    output.mkdir(exist_ok=True)
    with (output / '.observer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = importlib.util.spec_from_file_location('_interim_frozen_v25_runner', Path(__file__).with_name('run_v25_subset_comparison.py'))
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        plan, base = runner.verify(protocol, require_candidate=True, full_runtime=False)
        observer = Observer(protocol, plan, base.scoring)
        started = time.monotonic()
        while True:
            result = observer.tick()
            print(json.dumps({'observed_utc': result['observed_utc'], 'completed': result['completed_receipts'],
                              'total': result['attempt_count'], 'latest': str(output / 'latest.json')}), flush=True)
            if args.once or result['all_final_snapshots_processed'] or time.monotonic() - started >= MAX_WATCH_SECONDS:
                return 0
            time.sleep(min(args.interval, max(0., MAX_WATCH_SECONDS - (time.monotonic() - started))))


if __name__ == '__main__':
    raise SystemExit(main())
