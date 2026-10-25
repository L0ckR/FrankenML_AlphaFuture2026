"""Build isolated V41; no overwrite and no launch."""
import ast,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'versions/v41_semantic_admission'
BASE=ROOT/'submissions/frankenml_solution_v40_rev1_lossless_context_candidate_flat.zip'
BASE_SHA='eb03cc55d8a6ed32e9597b88263b2b31e3eb45e667a8a97d4afd55bc2df981c3'
OUT=ROOT/'submissions/frankenml_solution_v41_semantic_admission_fast_json_candidate_flat.zip'
CHANGED={'frankenml_candidates.py','frankenml_search.py','frankenml_llm.py','frankenml_providers.py','frankenml_engine.py','frankenml_worker.py'}
ADDED={'frankenml_preflight.py'}
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 assert sha(BASE.read_bytes())==BASE_SHA
 assert not OUT.exists()
 with zipfile.ZipFile(BASE) as old:
  oldnames=set(old.namelist()); assert len(oldnames)==56
  files={p.name:p.read_bytes() for p in (HERE/'src').glob('*.py')}
  assert set(files)==oldnames|ADDED
  changed={n for n in oldnames if old.read(n)!=files[n]};assert changed==CHANGED,changed
  for name,body in files.items():ast.parse(body,filename=name)
  with zipfile.ZipFile(OUT,'x',compression=zipfile.ZIP_DEFLATED) as new:
   for name,body in sorted(files.items()):
    info=zipfile.ZipInfo(name,date_time=(2026,10,24,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;new.writestr(info,body)
 with zipfile.ZipFile(OUT) as z:
  assert z.testzip() is None and len(z.namelist())==57 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist())
  assert all(z.read(n)==b for n,b in files.items())
 report={'schema':'v41_release_v1','status':'candidate_built_pending_exact_archive_validation','base_archive':str(BASE),'base_sha256':BASE_SHA,'archive':str(OUT),'archive_sha256':sha(OUT.read_bytes()),'flat_python_files':57,'changed_files':sorted(CHANGED),'added_files':sorted(ADDED),'files':{n:sha(b) for n,b in sorted(files.items())},'change':'Reject incompatible inherited recipes before training; explicit editable model roles; verified fast JSON MiMo policy; exact resource and fold admission before learner fit.','quality_guards_relaxed':False,'outer_data_read':False,'three_hour_run_started':False,'licenses':'Existing notices retained; new original code, no external source copied','limitations':['Functional verification and protocol latency do not establish model quality or a future zero-error provider.','Previously exposed development tasks; no independent holdout or SOTA claim.']}
 with (HERE/'release.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:report[k] for k in ['archive','archive_sha256','flat_python_files','changed_files','added_files']}))
if __name__=='__main__':main()
