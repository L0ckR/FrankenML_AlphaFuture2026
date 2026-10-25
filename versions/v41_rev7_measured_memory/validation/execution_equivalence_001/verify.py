"""Read-only exact execution-module equivalence; never relabel real fit evidence."""
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
OLD = ROOT / 'submissions/frankenml_solution_v41_rev4_novelty_contract_candidate_flat.zip'
NEW = ROOT / 'submissions/frankenml_solution_v41_rev7_measured_memory_candidate_flat.zip'
OLD_SHA = 'd7a6f26a5778494d8f59d1f7c20ba84483d2ee57e7fd4561962ea1b31c7595c4'
NEW_SHA = 'f906e16e3f27200ba46b27917b906f0e4a8a7b24712819d2bfa224e1e11954bd'
BASE = ROOT / 'versions/v41_semantic_admission/validation/rev4_actual_001'
EXPECTED = {
    'frankenml_llm.py': {'_measured_recipe_catalogue', '_planner_response_constraints', '_output_contract', 'Planner._bound_context_payload', 'Planner._compact_payload'},
    'frankenml_research.py': {'make_observed_facts'},
}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path': str(Path(p).resolve()), 'sha256': sha(p)}
def load(p): return json.loads(Path(p).read_text())
def functions(tree, prefix=''):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[prefix + node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.ClassDef):
            result.update(functions(node, prefix + node.name + '.'))
    return result

class Strip(ast.NodeTransformer):
    def __init__(self, names): self.names = {n.split('.')[-1] for n in names}
    def visit_FunctionDef(self, node):
        if node.name in self.names:
            return None
        return self.generic_visit(node)

assert sha(OLD) == OLD_SHA and sha(NEW) == NEW_SHA
with zipfile.ZipFile(OLD) as z: old = {n: z.read(n) for n in z.namelist()}
with zipfile.ZipFile(NEW) as z: new = {n: z.read(n) for n in z.namelist()}
assert set(old) == set(new) and len(old) == 57
assert all('/' not in n and n.endswith('.py') for n in old)
changed = sorted(n for n in old if old[n] != new[n])
assert set(changed) == set(EXPECTED), changed
changed_functions = {}
for name, expected in EXPECTED.items():
    a, b = ast.parse(old[name]), ast.parse(new[name])
    fa, fb = functions(a), functions(b)
    actual = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    assert actual == expected, (name, actual)
    assert ast.dump(Strip(expected).visit(a), include_attributes=False) == ast.dump(Strip(expected).visit(b), include_attributes=False)
    changed_functions[name] = sorted(actual)
old_inventory = {n: hashlib.sha256(v).hexdigest() for n, v in old.items()}
new_inventory = {n: hashlib.sha256(v).hexdigest() for n, v in new.items()}
summary_path, retired_path = BASE / 'summary.json', BASE / 'process_retired.json'
assert sha(summary_path) == '753682f0e26c4c68e9ffba0a34daf1a0314736fc9f65643ebacc905afa141b9c'
assert sha(retired_path) == 'f61bba31c06c4af1f5d3a20768bf046400fcb34c97a0b6e241772ea93bce67d3'
summary, retired = load(summary_path), load(retired_path)
assert summary['status'] == 'PASS' and summary['candidate_sha256'] == OLD_SHA
assert summary['source_sha256'] == old_inventory
assert summary['physical_base_fits'] == 28 and summary['full_refit_workers'] == 6
assert summary['api_calls'] == 0 and summary['external_data_read'] is False
assert retired['candidate_sha256'] == OLD_SHA and retired['no_owned_validation_workers_remaining'] is True and retired['remaining'] == []
files = [OLD, NEW, summary_path, retired_path, Path(__file__)]
for rec in summary['source_summaries']:
    p = Path(rec['path']); assert sha(p) == rec['sha256']
    child = load(p)
    assert child['source_sha256'] == old_inventory
    assert child.get('archive_sha256', child.get('candidate_sha256')) == OLD_SHA
    files.append(p)
result = {
    'schema': 'v41_execution_equivalence_contract_v1', 'status': 'PASS',
    'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'candidate_sha256': NEW_SHA, 'source_sha256': new_inventory,
    'candidate_archive': pin(NEW), 'source_actual_archive': pin(OLD),
    'source_actual_archive_sha256': OLD_SHA, 'source_actual_source_sha256': old_inventory,
    'changed_files': changed, 'changed_functions': changed_functions,
    'unchanged_files': sorted(set(old) - set(changed)), 'byte_identical_file_count': 55,
    'AST_review_prompt_and_observed_fact_projection_only': True,
    'unchanged_module_AST_outside_listed_functions': True,
    'model_engine_worker_guards_unchanged': True,
    'candidate_search_preprocessing_selection_unchanged': True,
    'execution_equivalent': True, 'quality_equivalent': False, 'live_behavior_equivalent': False,
    'real_fit_summary': pin(summary_path), 'process_retired': pin(retired_path),
    'source_actual_physical_base_fits': 28, 'source_actual_full_refit_workers': 6,
    'new_candidate_physical_fit_count': 0, 'new_candidate_refit_count': 0,
    'api_calls': 0, 'external_data_read': False, 'no_new_fits_or_api': True,
    'raw_actual_evidence_preserved': True,
    'scope': 'Rev4 has exact-archive physical fit/refit evidence. Rev7 has execution-module equivalence for the same fixed accepted recipes and data, not fresh exact-rev7 fits. Prompt/fact changes can alter live proposals; fresh final-archive planner checks are separately required. No quality, novelty, citation correctness, or live-loop equivalence is inferred.',
    'manual_AST_review': {
        'frankenml_llm.py': 'Typed recipe-control location and family parameter vocabulary added to rendered planner constraints/instructions; final packed visible facts catalog restored before unchanged hard wire-cap checks; read-only full completed-primary recipe identity catalogue added with explicit incomplete/unavailable/whole-omitted states and exact packing integrity. Response parser/admission AST and transport ceilings unchanged.',
        'frankenml_research.py': 'Only explicit inspect_trial.experiment measured score/utility added to observed facts through unchanged collision/type/nonfinite add() guard; no recursive arbitrary scan, estimator execution or acceptance predicate changed.'},
    'evidence_files': [pin(p) for p in files],
}
path = OUT / 'summary.json'
with path.open('x') as f: json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
print(json.dumps({'status': 'PASS', 'proof': pin(path), 'unchanged_files': 55, 'fresh_rev7_fits': 0}))
