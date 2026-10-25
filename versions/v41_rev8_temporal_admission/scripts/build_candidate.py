"""Separate V41 revision: typed recipe-control locations and exact visible nested trial facts."""
import ast,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'versions/v41_rev8_temporal_admission'
BASE=ROOT/'submissions/frankenml_solution_v41_semantic_admission_fast_json_candidate_flat.zip'
PARENT=ROOT/'submissions/frankenml_solution_v41_rev7_measured_memory_candidate_flat.zip'
OUT=ROOT/'submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    assert sha(BASE.read_bytes())=='9dd255a2cecfa112393a4fa98817c9a3c19e446f37b69eef4b22c5b5627f7d40'
    assert sha(PARENT.read_bytes())=='f906e16e3f27200ba46b27917b906f0e4a8a7b24712819d2bfa224e1e11954bd'
    files={p.name:p.read_bytes() for p in (HERE/'src').glob('*.py')}
    with zipfile.ZipFile(BASE) as z:
        assert len(files)==57 and set(files)==set(z.namelist());changed=sorted(n for n in files if files[n]!=z.read(n))
        assert changed==['frankenml_candidates.py','frankenml_llm.py','frankenml_llm_vocabulary.py','frankenml_research.py'],changed
    with zipfile.ZipFile(PARENT) as z:assert [n for n in files if files[n]!=z.read(n)]==['frankenml_candidates.py','frankenml_llm_vocabulary.py']
    for n,b in files.items():ast.parse(b,filename=n)
    with zipfile.ZipFile(OUT,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n,b in sorted(files.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,10,24,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;z.writestr(info,b)
    with zipfile.ZipFile(OUT) as z:assert z.testzip() is None and len(z.namelist())==57 and all(z.read(n)==b for n,b in files.items())
    report={'schema':'v41_rev8_release_v1','status':'built_pending_exact_archive_validation','archive':str(OUT),'archive_sha256':sha(OUT.read_bytes()),'base_archive':str(BASE),'base_sha256':sha(BASE.read_bytes()),'parent_archive':str(PARENT),'parent_sha256':sha(PARENT.read_bytes()),'flat_python_files':57,'changed_files':changed,'files':{n:sha(b) for n,b in files.items()},'model_worker_engine_split_quality_guards_bytes_unchanged':True,'quality_guards_relaxed':False,'outer_data_read':False,'scope':'Shared data-free temporal semantic admission and explicit legal lag vocabulary; model math, encoder checks, temporal quality and citation guards unchanged.'}
    with (HERE/'release.json').open('x') as s:json.dump(report,s,indent=2)
    print(json.dumps({'archive':str(OUT),'sha256':report['archive_sha256'],'files':57,'changed':changed}))
if __name__=='__main__':main()
