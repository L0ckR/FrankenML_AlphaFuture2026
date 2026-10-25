"""Assemble evidence only after every final-candidate preparation gate passed."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads(Path(path).read_text())


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--actual', type=Path, required=True)
    parser.add_argument('--contracts', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--source-review', type=Path, required=True)
    parser.add_argument('--orchestration', type=Path, required=True)
    parser.add_argument('--output-name', default='prelaunch_checks.json')
    parser.add_argument('--extra-evidence', type=Path, action='append', default=[])
    args = parser.parse_args()
    archive = record(args.archive)
    with zipfile.ZipFile(args.archive) as z:
        sources = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
    assert len(sources) == 57 and all('/' not in x and x.endswith('.py') for x in sources)
    base = args.validation
    assert Path(args.output_name).name == args.output_name
    final = base / args.output_name
    assert not final.exists(), 'Never overwrite a prelaunch manifest'
    actual = read(args.actual / 'summary.json')
    assert actual['status'] == 'PASS' and actual['candidate_sha256'] == 'd7a6f26a5778494d8f59d1f7c20ba84483d2ee57e7fd4561962ea1b31c7595c4'
    assert actual['physical_base_fits'] == 28 and actual['full_refit_workers'] == 6
    assert actual['all_owned_validation_workers_retired'] is True
    review = read(args.review)
    assert review['status'] in {'PASS','PASS_ORCHESTRATION_REVIEW'} or (review.get('schema') == 'v41_rev7_independent_final_operational_alignment_v1' and review['status'] == 'PASS_REVIEW')
    if review.get('schema') == 'v41_rev7_independent_final_operational_alignment_v1':
        assert review['candidate_sha256'] == archive['sha256']
        for path, digest in review['source_sha256'].items():
            assert record(path)['sha256'] == digest
    assert read(args.source_review)['status'] == 'PASS'
    execution_path = args.actual / 'execution_admission_exactzip_001/summary.json'
    execution = read(execution_path)
    assert execution['status'] == 'PASS' and execution['candidate_sha256'] == actual['candidate_sha256']
    assert all(name in {'frankenml_llm.py','frankenml_research.py'} or digest==sources[name] for name,digest in execution['source_sha256'].items()) and all(x['status'] == 'PASS' for x in execution['cases'])
    required_cases = {'captured_oof_exact_required_training_plans', 'captured_exact_training_preparation_no_estimator',
                      'captured_real_worker_rejection', 'small_gaussian_real_fit_refit_reload',
                      'locked_t034_original_primary_and_full_refit_reload'}
    assert {x['name'] for x in execution['cases']} == required_cases
    source_contract_path = ROOT / 'versions/v41_semantic_admission/validation/execution_admission_source_contract_001.json'
    source_contract = read(source_contract_path)
    assert source_contract['status'] == 'PASS' and source_contract['checks']['unexpected_errors_not_masked'] is True
    for ref in source_contract['source_files']:
        assert record(ref['path']) == ref and sources[Path(ref['path']).name] == ref['sha256']
    preflight_path = ROOT / 'versions/v41_rev4_novelty_contract/validation/prefit_admission_contract.json'
    equivalence_path=base/'execution_equivalence_001/summary.json'
    equivalence=read(equivalence_path)
    assert equivalence['status']=='PASS' and equivalence['candidate_sha256']==archive['sha256']
    paths = {
        'temporal_fit_refit_summary': args.actual / 'materialized_exactzip_001/summary.json',
        'lossless_payload_contract': base / 'lossless_exact_001/summary.json',
        'actual_payload_contract': base / 'actual_payload_exact_001/summary.json',
        'semantic_contract': base / 'semantic_exact_001/summary.json',
        'preflight_contract': preflight_path,
        'wire_latency_contract': ROOT / 'versions/v41_semantic_admission/validation/wire_latency_selection_exact_001.json',
        'historical_failed_planner_contract_record': ROOT / 'versions/v41_rev2_contract/validation/live_contract_001/summary.json',
        'historical_failed_novelty_contract_record': ROOT / 'versions/v41_rev3_evidence_contract/validation/live_contract_001/summary.json',
        'historical_failed_typed_contract_record': ROOT / 'versions/v41_rev4_novelty_contract/validation/live_contract_001/summary.json',
        'historical_failed_packed_facts_contract_record': ROOT / 'versions/v41_rev5_typed_contract/validation/live_contract_001/summary.json',
        'historical_failed_measured_memory_contract_record': ROOT / 'versions/v41_rev6_complete_context/validation/live_contract_001/summary.json',
        'execution_equivalence_contract': equivalence_path,
        'planner_live_contract': base / 'live_contract_001/summary.json',
    }
    planner = read(paths['planner_live_contract'])
    assert planner['status'] == 'PASS' and planner['candidate_sha256'] == archive['sha256']
    assert planner['all_production_accepted'] and planner['no_pending_duplicates']
    assert planner['live_provider_calls'] >= 6
    files = {}
    def add(ref):
        assert record(ref['path']) == {'path': str(Path(ref['path']).resolve()), 'sha256': ref['sha256']}
        files[str(Path(ref['path']).resolve())] = record(ref['path'])
    def gather(value):
        if isinstance(value, dict):
            if {'path', 'sha256'} <= value.keys(): add(value)
            for child in value.values(): gather(child)
        elif isinstance(value, list):
            for child in value: gather(child)
    extras = [args.review, args.contracts, args.contracts.parent / 'started.json',
              args.actual / 'summary.json', args.actual / 'process_retired.json', execution_path,
              args.actual / 'materialized_exactzip_001/process_retired.json',
              args.actual / 'wholeblend_exactzip_001/summary.json',
              args.orchestration, base / 'source_contract_001.json',
              args.source_review,
              ROOT / 'experiments/v41_rev2_three_hour_20261024/machine_readiness.json',
              ROOT / 'versions/v41_rev3_evidence_contract/validation/prelaunch_blocked_001.json',
              ROOT / 'versions/v41_semantic_admission/validation/rev2_actual_001/summary.json',
              ROOT / 'versions/v41_semantic_admission/validation/rev3_actual_001/summary.json']
    extras += args.extra_evidence
    for path in list(paths.values()) + extras:
        add(record(path)); gather(read(path))
    add(record(__file__))
    result = {'schema': 'v41_rev2_prelaunch_stage_validation_v1', 'candidate_sha256': archive['sha256'],
              'source_sha256': sources, 'quality_claim': False, 'pipeline_revision': 'v41_rev2',
              'live_provider_calls': 24 + 4 + 3 + 3 + 2 + 4 + planner['live_provider_calls'],
              'live_provider_scope': 'Historical latency24, rejected rev2 planner4, rev3 novelty3, rev4 typed3, rev5 packed-facts2, rev6 measured-memory4, fresh current planner cases. Fresh launch probe is separate.',
              'physical_base_fits_current_candidate': 0, 'full_refit_workers_current_candidate': 0,
              'execution_equivalent_source_actual_fits': 28, 'execution_equivalent_source_actual_full_refits': 6,
              'checks': dict.fromkeys(('scheduler_contract', 'request_and_feedback_contract', 'physical_resource_contract',
                  'runner_contract', 'execution_equivalent_real_fit_refit', 'lossless_payload_contract', 'actual_payload_contract',
                  'semantic_contract', 'preflight_contract', 'wire_latency_contract', 'planner_live_contract', 'independent_review'), True),
              **{key: record(path) for key, path in paths.items()}, 'evidence_files': list(files.values())}
    staged = base / (args.output_name + '.staging')
    assert not staged.exists(), 'Preserve any prior failed assembly attempt'
    staged.write_text(json.dumps(result, indent=2) + '\n')
    spec = importlib.util.spec_from_file_location('_assemble_runner', ROOT / 'scripts/run_v41_rev2_comparison.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.validation_record(staged, {'sha256': archive['sha256'], 'source_files': sources})
    staged.rename(final)
    print(json.dumps({'status': 'PASS', 'manifest': record(final), 'evidence_files': len(files)}))


if __name__ == '__main__':
    main()
