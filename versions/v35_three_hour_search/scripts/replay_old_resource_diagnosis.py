"""Controlled retrospective diagnosis, never a new qualification of old runs.

The production V35 qualifier rejects old ZIPs. This test alone substitutes the
four known old archive/version bindings in an isolated module and inserts the
reviewed finite-duration consumer into the old archive namespace. It writes a
NEW summary; every old terminal/evidence receipt is required to remain unchanged.
No model, API, scorer, external labels or prediction values are executed/read.
"""
from __future__ import annotations
import argparse, ast, contextlib, copy, hashlib, importlib.util, json, sys
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'experiments/v34_hourly_20261024/comparison_hourly/comparison_plan.json'
PLAN_SHA='dbfb2d3cd107103298b2efdc86dc492ad66339ef3b8ca678da15e1a443b60637'
ARCHIVES={'v33':'fe4b910a609af90038b2b9dd16d8c15c1e22bae65524e9fc833a634fb5e01ea0',
          'v34':'cd4c0836581da71ef28a0cc4fe13ba7b09c740ba5415b11adb49057886c0ed1a'}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise ValueError('diagnosis_output_already_exists')
    if digest(PLAN)!=PLAN_SHA:raise ValueError('old_plan_changed')
    full=load(ROOT/'scripts/audit_v35_tools.py','_v35_retrospective_only')
    full.verify_dependencies()
    original_archives=copy.deepcopy(full.ARCHIVE_SHA256)
    if any(value in ARCHIVES.values() for value in original_archives.values()):raise ValueError('production_v35_aliases_old_archive')
    full.ARCHIVE_SHA256=ARCHIVES.copy();full.ARCHITECTURES={v:'sequential_'+v for v in ARCHIVES}
    original_load=full.load_pinned
    def diagnostic_load(path,name):
        module=original_load(path,name)
        if Path(path).name=='audit_v35_atomic_ensemble.py':
            module.ALLOWED_ARCHIVES=set(ARCHIVES.values())
            # Exact old code identity is checked, never rewritten as V35 code.
            original_archive=module._archive
            def bound_old_archive(path,expected):
                with zipfile.ZipFile(path) as z:
                    inv={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
                module.ATOMIC_SOURCE_SHA256={n:inv[n] for n in module.ATOMIC_SOURCE_SHA256}
                return original_archive(path,expected)
            module._archive=bound_old_archive
        return module
    full.load_pinned=diagnostic_load
    consumer=full.consumer_module();archive_modules=consumer.archive_modules
    source_path=ROOT/'versions/v35_three_hour_search/src/frankenml_evidence_memory.py'
    source=source_path.read_text();tree=ast.parse(source)
    functions=[ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name in {'physical_resources_match','verify_secondary_history_fact'}]
    if len(functions)!=2:raise ValueError('new_consumer_functions_missing')
    @contextlib.contextmanager
    def new_consumer_old_artifact_namespace(archive,expected):
        with archive_modules(archive,expected) as (memory,planner):
            exec(compile('\n\n'.join(functions),str(source_path)+':retrospective_only','exec'),memory.__dict__)
            yield memory,planner
    consumer.archive_modules=new_consumer_old_artifact_namespace
    full.consumer_module=lambda:consumer
    plan=json.loads(PLAN.read_text());rows=[]
    for job in plan['schedule']:
        if job['seed']!=20261028:continue
        directory=PLAN.parent/'runs'/job['attempt_id']
        receipt=directory/'harness_receipt.json';evidence=directory/'evidence.json'
        if not receipt.is_file() or not evidence.is_file():raise ValueError('expected_completed_old_attempt_missing')
        before={str(p):digest(p) for p in [receipt,evidence]}
        old=json.loads(evidence.read_text());old_receipt=json.loads(receipt.read_text())
        old_runner=full.load_pinned(ROOT/'scripts/run_v26_comparison.py','_v35_retrospective_runner')
        _,base=old_runner.helpers()
        result=full.audit_attempt(directory,job,plan,base=base)
        if any(digest(p)!=s for p,s in before.items()):raise ValueError('historical_artifact_changed')
        rows.append({'attempt_id':job['attempt_id'],'historical_receipt_passed':old_receipt['passed'],
            'historical_failed_checks':[k for k,v in old['checks'].items() if v is False],
            'hypothetical_new_consumer_failed_checks':[k for k,v in result['checks'].items() if v is False],
            'hypothetical_new_consumer_all_checks_passed':result['passed'],
            'original_artifact_sha256':before,'old_artifacts_unchanged':True,
            'secondary_fact_consumer':{k:v for k,v in result['v35_secondary_fact_audit']['consumer']['secondary_fact_integrity'].items() if k!='proofs'},
            'atomic_integrity':result['v35_atomic_builtin_audit']['integrity'],
            'whole_recipe_admission_integrity':result['v35_tools_audit']['whole_recipe_admission']['integrity'],
            'llm_feedback_mismatches':result['llm_audit']['feedback_mismatches'],
            'research_remaining_errors':result['research_audit']['errors']})
    report={'scope':'hypothetical corrected consumer on exact historical artifacts; NOT qualification, promotion, metrics or new live attempts',
        'historical_verdicts_modified':False,'production_v35_accepts_historical_archives':False,
        'controlled_overrides':['archive/version mapping for four pinned old runs only','atomic source inventory matched to each actual old ZIP','new duration consumer function in old archive module namespace'],
        'new_consumer_source_sha256':digest(source_path),'qualifier_source_sha256':digest(ROOT/'scripts/audit_v35_tools.py'),
        'plan_sha256':PLAN_SHA,'fits':0,'api_calls':0,'external_metrics_read':False,'attempts':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'output':str(args.output),'sha256':digest(args.output),'attempts':[{k:r[k] for k in ['attempt_id','historical_receipt_passed','hypothetical_new_consumer_failed_checks']} for r in rows]},indent=2))

if __name__=='__main__':main()
