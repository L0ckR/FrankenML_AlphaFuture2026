"""Read-only inner JSON replay; no labels, predictions, fits, or provider calls."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'staged_source'))
from frankenml_evidence_memory import canonical_json, inspect_generated_code, research_memory, research_memory_archive, sha256

repo = Path(__file__).resolve().parents[2]
source = repo / 'experiments/v18_rev3_full_budget_20261022/runs/adaptive/original_classification_shift/task/frankenml_runs/20261021T223716_7511c4a779aa4bcabf9f48cce329a4ee'
out = Path(__file__).resolve().parent / 'evidence_memory_replay'
out.mkdir(exist_ok=True)
history = json.loads((source / 'trials.json').read_text())
results = json.loads((source / 'research_results.json').read_text())
archive = research_memory_archive(history, results)
(out / 'archive.json').write_text(canonical_json(archive) + '\n')
summary = {'scope': 'Read-only completed adaptive inner-log replay. No outer labels, arrays, model fits or API calls. No new quality result.',
    'input_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in ('trials.json', 'research_results.json')},
    'archive_sha256': sha256(archive), 'primary_records': len(history), 'research_records': len(results), 'views': {}}
for limit in (1600, 4000, 8000, 18000):
    view = research_memory(history, results, [], limit)
    (out / f'view_{limit}.json').write_text(json.dumps(view, ensure_ascii=False, indent=2) + '\n')
    summary['views'][limit] = {'wire_characters': len(json.dumps(view, ensure_ascii=False)),
        'latest_llm_comparison': view['latest_llm_parent_comparison'], 'adverse_visible': view['adverse_comparisons_visible'],
        'adverse_total': view['adverse_comparisons_total'], 'omitted': view['omitted_adverse']['count']}
summary['freeform_criterion_unavailable'] = all(r['acceptance']['freeform_reason'] is None for r in archive['secondary_comparisons'])
record = next(r for r in history if r['trial_id'].startswith('t009_'))
page = inspect_generated_code(record)
(out / 'generated_code_page.json').write_text(json.dumps(page, ensure_ascii=False, indent=2) + '\n')
summary['inspected_code_sha256'] = page['source_sha256']
(out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'archive_sha256': summary['archive_sha256'], 'views': {
    k: {field: v[field] for field in ('wire_characters', 'adverse_visible', 'omitted')} for k, v in summary['views'].items()}}, indent=2))
