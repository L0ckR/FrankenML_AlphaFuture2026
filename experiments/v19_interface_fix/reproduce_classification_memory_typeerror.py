#!/usr/bin/env python3
"""Synthetic-only reproduction against the unchanged V19 archive.

No benchmark files, network, fitted models or evaluator inputs are used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

EXPECTED_ARCHIVE_SHA256 = '01fe8383623da0db0f213fcad726e9d93424f7156fa0f60c1251ab61f87fca2f'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path(__file__).resolve().parents[2]
                        / 'submissions/frankenml_solution_v19_flat.zip')
    args = parser.parse_args()
    os.sched_setaffinity(0, {0})
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    archive = args.archive.resolve()
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_sha != EXPECTED_ARCHIVE_SHA256:
        raise ValueError('This reproduction is pinned to the original frozen V19 archive')
    sys.path.insert(0, str(archive))
    import numpy as np
    from frankenml_metrics import metric_summary
    from frankenml_evidence_memory import research_memory_archive
    from frankenml_journal import json_default
    from frankenml_llm import Planner

    diagnostics = metric_summary(np.array([0, 1, 1, 0]),
        np.array([[.8, .2], [.8, .2], [.2, .8], [.2, .8]]),
        'classification', 'macro_f1', classes=['a', 'b'])
    record = {'trial_id': 'synthetic', 'origin': 'builtin', 'status': 'ok',
              'candidate': {'family': 'linear'}, 'diagnostics': diagnostics}
    output = {'archive_sha256': archive_sha, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'benchmark_inputs_read': False, 'model_fits': 0, 'api_calls': 0,
              'confusion_scalar_types': {k: type(v).__name__ for k, v in diagnostics['largest_confusions'][0].items()}}
    try:
        research_memory_archive([record], [])
    except TypeError as error:
        output['raw_archive_error'] = str(error)
    else:
        raise AssertionError('Expected the frozen raw-record serialization failure')
    normalized = json.loads(json.dumps(record, default=json_default, allow_nan=False))
    output['journal_roundtrip_archive_succeeds'] = isinstance(research_memory_archive([normalized], []), dict)
    with tempfile.TemporaryDirectory(prefix='v19_typeerror_repro_') as directory:
        planner = SimpleNamespace(task={'task_type': 'classification', 'metric': 'macro_f1'},
            toolkit_enabled=True, work_dir=Path(directory), budget_status=lambda: {},
            _recent_proposal_rejections=[], _log=lambda *args: None)
        try:
            Planner._compact_payload(planner, {}, [record], [record], 180, {})
        except TypeError as error:
            output['planner_before_http_error'] = str(error)
        else:
            raise AssertionError('Expected toolkit-on planning context to fail before HTTP')
        output['archive_written_before_failure'] = any(Path(directory).iterdir())
        planner.toolkit_enabled = False
        output['toolkit_off_context_builds'] = isinstance(
            Planner._compact_payload(planner, {}, [record], [record], 180, {}), dict)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
