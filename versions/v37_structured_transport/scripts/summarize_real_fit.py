#!/usr/bin/env python3
"""Validate durable synthetic worker proofs and write a one-use launch summary."""
import argparse
import json
from pathlib import Path

from real_fit_validation import process_identity, retired_proofs, shared


def artifact(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'sha256': shared.sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    verification = json.loads((output / 'verification.json').read_text())
    reload = json.loads((output / 'whole_blend_reload.json').read_text())
    assert verification['passed'] is True and not verification['failures']
    assert len(verification['cases']) == 10
    assert reload['status'] == 'PASS' and len(reload['cases']) == 2
    assert reload['candidate_sha256'] == verification['archive_sha256']
    assert reload['original_verification_sha256'] == shared.sha(output / 'verification.json')
    assert shared.sha(verification['archive']) == verification['archive_sha256']
    assert process_identity(verification['validator_process']['pid']) != verification['validator_process']
    for name, digest in verification['source_sha256'].items():
        assert shared.sha(output / 'package' / name) == digest
    assert shared.sha(output / 'validator_source.py') == verification['helper_sha256']
    retired_proofs([Path(row['path']) for row in verification['retirement_proofs']])
    cases = []
    for row in verification['cases']:
        name = row.get('name', 'whole_blend_' + row.get('case', ''))
        assert row['passed'] is True and row['provider_calls'] == 0
        run = Path(row['publication']['run_directory'] if 'publication' in row else row['run_directory'])
        assert run.is_relative_to(output / name)
        state = json.loads((run / 'submission_state.json').read_text())
        assert state['source'] == 'full_data_refit' and state['full_refit_complete'] is True
        assert state['trained_prediction'] is True
        evidence = []
        for path in sorted(run.glob('**/evidence.json')):
            record = json.loads(path.read_text())
            assert record['worker_started'] is True and record['training_completed'] is True
            assert record['status'] == 'ok'
            execution = json.loads((path.parent / 'execution.json').read_text())
            assert execution['returncode'] == 0 and execution['status'] == 'ok'
            result = json.loads((path.parent / 'result.json').read_text())
            assert result['isolation']['network_isolated'] is True
            assert result['isolation']['filesystem_isolated'] is True
            refit = record.get('purpose') == 'full_refit'
            if refit:
                assert record['refit_completion']['complete'] is True
                assert record['actual_training_rows'] == record['actual_training_target_rows']
                assert record['actual_validation_rows'] == 0
            evidence.append(dict(artifact(path), trial_id=record['trial_id'],
                purpose=record.get('purpose'), family=record['candidate']['family'],
                actual_training_rows=record['actual_training_rows'],
                actual_validation_rows=record['actual_validation_rows'],
                elapsed_seconds=record['elapsed_seconds'],
                completion=record.get('refit_completion'), full_refit=refit,
                request=artifact(path.parent/'request.json'),
                result=artifact(path.parent/'result.json'),
                execution=artifact(path.parent/'execution.json')))
        refits = [proof for proof in evidence if proof['full_refit']]
        assert len(refits) == 1
        assert len(state['members']) == 1
        assert state['members'][0]['fit_evidence_sha256'] == refits[0]['sha256']
        assert state['members'][0]['full_data_refit'] is True
        for relative, digest in row['input_sha256'].items():
            assert shared.sha(output/name/'task'/relative) == digest
        if 'publication' in row:
            assert row['publication']['serialized_predictions_equal'] is True
            reload_proof = {'verified_in_main_learner_case': True,
                'model_sha256': row['publication']['model_sha256']}
        else:
            reload_proof = next(proof for proof in reload['cases'] if proof['case'] == name)
            assert reload_proof['csv_equal'] and reload_proof['serialization_roundtrip_equal']
            for entry in reload_proof['artifacts']:
                assert shared.sha(entry['path']) == entry['sha256']
        paths = [run/'refit_plan.json', run/'selection.json', run/'submission_state.json',
                 run/'final_test_predictions.npz', run.parent.parent/'submission.csv',
                 Path(refits[0]['path']).parent/'model.pkl']
        assert shared.sha(run.parent.parent/'submission.csv') == state['csv_sha256']
        cases.append({'name': name, 'status': 'PASS', 'fit_status': 'PASS',
            'refit_status': 'PASS', 'publication_status': 'PASS', 'saved_reload_status': 'PASS',
            'fit_count': len(evidence), 'full_refits': len(refits), 'evidence': evidence,
            'artifacts': {path.name: artifact(path) for path in paths},
            'input_sha256': row['input_sha256'], 'case_confirmation': row.get('confirmation'),
            'publication_source': state['source'], 'saved_reload': reload_proof})
    fit_count = sum(row['fit_count'] for row in cases)
    refit_count = sum(row['full_refits'] for row in cases)
    assert fit_count == 34 and refit_count == 10
    summary = {'schema_version': 1, 'status': 'PASS',
        'candidate_sha256': verification['archive_sha256'],
        'candidate_archive': verification['archive'], 'source_sha256': verification['source_sha256'],
        'model_fits': fit_count, 'full_refits': refit_count, 'required_case_count': 10,
        'live_provider_calls': 0, 'original_task_data_read': False, 'external_test_targets_read': False,
        'cases': cases, 'wall_seconds': verification['wall_seconds'],
        'cpu_affinity': verification['cpu_affinity'], 'threads': verification['threads'],
        'network': verification['network'], 'verification': artifact(output/'verification.json'),
        'saved_blend_reload': artifact(output/'whole_blend_reload.json'),
        'executed_validator': artifact(output/'validator_source.py'),
        'summarizer': artifact(__file__), 'retirement_proofs': verification['retirement_proofs'],
        'validator_process_retired': True,
        'limitations': ['Controlled synthetic recipes do not prove original task quality, spontaneous LLM tool choice or three-hour reliability.',
            'No provider calls; network blocked. Worker invocation count differs from nested estimator count.']}
    with (output/'summary.json').open('x') as file:
        json.dump(summary, file, indent=2)
        file.write('\n')
    print(json.dumps({'status':'PASS','cases':len(cases),'model_fits':fit_count,
        'full_refits':refit_count,'summary':artifact(output/'summary.json')}))


if __name__ == '__main__':
    main()
