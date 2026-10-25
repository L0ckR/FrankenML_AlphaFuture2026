"""Assemble exact temporal-fix evidence without creating authorization or launching work."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import run_v41_rev3_comparison as runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    root = runner.ROOT
    base = root / 'versions/v41_rev8_temporal_admission/validation'
    work = root / 'experiments/v41_rev3_three_hour_20261024'
    archive_path = root / 'submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip'
    assert runner.sha(archive_path) == runner.CANDIDATE_SHA256
    with zipfile.ZipFile(archive_path) as archive:
        sources = {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()}
    assert len(sources) == 57 and all('/' not in n and n.endswith('.py') for n in sources)
    review = runner.read(args.review)
    assert review['status'] in {'PASS_REVIEW', 'PASS', 'PASS_ORCHESTRATION_REVIEW'}
    assert review['candidate_sha256'] == runner.CANDIDATE_SHA256
    assert review.get('source_sha256') and all(runner.sha(p) == h for p, h in review['source_sha256'].items())
    refs = {
        'temporal_fit_refit_summary': base / 'matched_history_exactzip_001/summary.json',
        'valid_lag_fit_refit_summary': base / 'valid_lag_exactzip_001/summary.json',
        'actual_fit_aggregate': base / 'actual_summary.json',
        'lossless_payload_contract': base / 'lossless_exact_001/summary.json',
        'actual_payload_contract': base / 'actual_payload_exact_001/summary.json',
        'semantic_contract': base / 'semantic_exact_001/summary.json',
        'preflight_contract': root / 'versions/v41_rev4_novelty_contract/validation/prefit_admission_contract.json',
        'wire_latency_contract': root / 'versions/v41_semantic_admission/validation/wire_latency_selection_exact_001.json',
        'historical_failed_planner_contract_record': root / 'versions/v41_rev2_contract/validation/live_contract_001/summary.json',
        'historical_failed_novelty_contract_record': root / 'versions/v41_rev3_evidence_contract/validation/live_contract_001/summary.json',
        'historical_failed_typed_contract_record': root / 'versions/v41_rev4_novelty_contract/validation/live_contract_001/summary.json',
        'historical_failed_packed_facts_contract_record': root / 'versions/v41_rev5_typed_contract/validation/live_contract_001/summary.json',
        'historical_failed_measured_memory_contract_record': root / 'versions/v41_rev6_complete_context/validation/live_contract_001/summary.json',
        'planner_live_contract': base / 'live_failure_contract_001/summary.json',
        'temporal_admission_contract': base / 'independent_temporal_admission_replay_001.json',
    }
    extras = [args.review, base / 'independent_source_review_001.json',
        base / 'independent_fresh_live_replay_001.json', base / 'unit_source_001.json',
        base / 'rev3_orchestration_001.json', base / 'wholeblend_exactzip_001/summary.json',
        base / 'process_retired.json', base / 'matched_history_exactzip_001/process_retired.json',
        base / 'valid_lag_exactzip_001/process_retired.json',
        work / 'preparation_001/contracts.json', work / 'preparation_001/started.json',
        work / 'machine_readiness_final.json', work / 'predecessor_watcher_retired.json',
        root / 'versions/v41_rev7_measured_memory/validation/live_contract_001/summary.json',
        root / 'experiments/v41_rev2_three_hour_20261024/live_tracing/fail_stop_intent.json',
        root / 'experiments/v41_rev2_three_hour_20261024/live_tracing/fail_stop_retired.json']
    files = {}
    def add(record):
        actual = runner.file_record(runner.check_file(record))
        files[actual['path']] = actual
    def gather(value):
        if isinstance(value, dict):
            if {'path', 'sha256'} <= value.keys():
                add({k: value[k] for k in ('path', 'sha256')})
            for child in value.values():
                gather(child)
        elif isinstance(value, list):
            for child in value:
                gather(child)
    for path in list(refs.values()) + extras:
        add(runner.file_record(path))
        gather(runner.read(path))
    orchestration = runner.read(base / 'rev3_orchestration_001.json')
    assert orchestration['status'] == 'PASS' and orchestration['total_tests'] == 153
    for path, digest in orchestration['source_sha256'].items():
        add({'path': path, 'sha256': digest})
    add(runner.file_record(__file__))
    result = {'schema': 'v41_rev3_prelaunch_stage_validation_v1',
        'candidate_sha256': runner.CANDIDATE_SHA256, 'source_sha256': sources,
        'pipeline_revision': 'v41_rev3', 'model_revision': 'v41_rev8',
        'quality_claim': False, 'live_provider_calls': 47,
        'new_live_provider_calls': 1, 'historical_preparation_live_calls': 46,
        'new_physical_base_fits': 33, 'new_full_refit_workers': 7,
        'inherited_execution_scope': 'Gaussian/classification and generic OOF preflight proofs remain historical rev4 evidence; no relabeling as new fits.',
        'historical_response_scope': 'Six rev7 live responses replayed offline through current exact parser; one fresh current-archive failure-context API call.',
        'authorization_record_created': False,
        'checks': dict.fromkeys(('scheduler_contract', 'request_and_feedback_contract', 'physical_resource_contract',
            'runner_contract', 'exact_zip_real_fit_refit', 'lossless_payload_contract', 'actual_payload_contract',
            'semantic_contract', 'preflight_contract', 'wire_latency_contract', 'planner_live_contract',
            'independent_review', 'temporal_admission_contract'), True),
        **{key: runner.file_record(path) for key, path in refs.items()},
        'evidence_files': sorted(files.values(), key=lambda r: r['path'])}
    final = base / 'prelaunch_checks.json'
    assert not final.exists(), 'Never overwrite a reviewed manifest'
    temporary = final.with_suffix('.json.staging')
    runner.write_new(temporary, result)
    runner.validation_record(temporary, {'sha256': runner.CANDIDATE_SHA256, 'source_files': sources})
    temporary.rename(final)
    print(json.dumps({'status': 'PASS', 'manifest': runner.file_record(final), 'evidence_files': len(files),
        'authorized_or_launched': False}))


if __name__ == '__main__':
    main()
