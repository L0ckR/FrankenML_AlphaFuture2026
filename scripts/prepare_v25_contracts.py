#!/usr/bin/env python3
"""Seal archive-derived loader/split contracts without fitting or outer reads.

Uses a v25 constructor-only worker in a fresh credential-free process. Its
serialization reuses v21; Engine now supplies its own valid invocation ID.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

import prepare_v21_comparison_inputs as shared


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/prepare_v25_constructor.py"
SEED = 20261028
ARCHIVE_SHA = "95998dc258f791a9be2f985f86fc28aa3e61fbb80bdd119dca14058da5b8c447"
SETTINGS = {"FRANKEN_SECONDS":"3600", "FRANKEN_THREADS":"8", "FRANKEN_MEMORY_MB":"24576",
    "FRANKEN_SEED":str(SEED), "FRANKEN_BUDGET_MODE":"time", "FRANKEN_LLM_EXECUTION":"async",
    "FRANKEN_LLM_LOOP":"adaptive", "FRANKEN_LLM":"1", "FRANKEN_LLM_FEATURES":"1",
    "FRANKEN_LLM_TOOLKIT":"1", "FRANKEN_POLICY":"portfolio", "FRANKEN_REFIT":"1",
    "FRANKEN_TRIAL_SECONDS":"720", "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
    "MKL_NUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1", "PYTHONNOUSERSITE":"1",
    "PYTHONDONTWRITEBYTECODE":"1", "PYTHONHASHSEED":str(SEED)}


def prepare(manifest_path, output_root, archive):
    manifest_path,output_root,archive=map(lambda p:Path(p).resolve(),(manifest_path,output_root,archive))
    source=shared.read_json(manifest_path)
    if source["seed"]!=SEED or set(source["cases"])!={"trec_question_text","protein_rmsd"}:
        raise ValueError("Unexpected preselected case set or seed")
    output_root.mkdir(parents=True,exist_ok=False)
    shared.write_new(output_root/"started.json",{"created_utc":datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256":shared.sha(manifest_path),"archive_sha256":ARCHIVE_SHA,
        "wrapper_sha256":shared.sha(__file__),"worker_sha256":shared.sha(WORKER),
        "shared_serializer_sha256":shared.sha(shared.__file__),
        "settings":SETTINGS,"models_fitted":0,"provider_calls":0,"outer_arrays_opened":False})
    extracted=output_root/"source"
    files=shared.extract_archive(archive,ARCHIVE_SHA,extracted)
    env={k:v for k,v in os.environ.items() if k in {"PATH","LANG","LC_ALL","LD_LIBRARY_PATH","TMPDIR"}}
    env.update(SETTINGS)
    cases={}
    for case_id,item in source["cases"].items():
        case=Path(item["case_directory"])
        if set(item["input_sha256"])!=set(shared.FILES):raise ValueError("Unexpected case file set")
        for name,digest in item["input_sha256"].items():
            if shared.sha(case/name)!=digest:raise ValueError("Prepared case changed before constructor")
        request={"case_id":case_id,"case_directory":str(case),"seed":SEED,
            "archive":str(archive),"archive_sha256":ARCHIVE_SHA,"extracted_source":str(extracted),
            "source_files":files,"probe_directory":str(output_root/"probes"/case_id),
            "artifacts_directory":str(output_root/"contracts"/case_id)}
        request_path=output_root/"requests"/f"{case_id}.json"
        shared.write_new(request_path,request)
        with request_path.with_suffix(".log").open("x") as log:
            completed=subprocess.run([sys.executable,str(WORKER),
                "--request",str(request_path)],env=env,cwd=output_root,stdout=log,stderr=subprocess.STDOUT,
                timeout=180)
        if completed.returncode:raise RuntimeError("Constructor failed; preserve request and log: "+str(request_path))
        report_path=Path(request["artifacts_directory"])/"preparation_report.json"
        report=shared.read_json(report_path)
        metadata={**item["metadata"],**report["canonical_metadata"]}
        cases[case_id]={**item,"metadata":metadata,"task_sha256":shared.sha(case/"task.md"),
            "case_sha256":{k:v for k,v in item["input_sha256"].items() if k.startswith("data/")},
            "common_split":report["common_split"],"input_contract":report["input_contract"],
            "preparation_report":{"path":str(report_path),"sha256":shared.sha(report_path)},
            "confirmation_available":bool(report["split_counts"]["confirmation_indices"])}
    result={"schema_version":1,"seed":SEED,"cases":cases,"new_cases":list(cases),
        "source_manifest":{"path":str(manifest_path),"sha256":shared.sha(manifest_path)},
        "current_archive":{"path":str(archive),"sha256":ARCHIVE_SHA},
        "settings":SETTINGS,"preparation_script_sha256":shared.sha(__file__),
        "constructor_worker_sha256":shared.sha(WORKER),"shared_serializer_sha256":shared.sha(shared.__file__),
        "models_fitted":0,"provider_calls":0,
        "outer_arrays_opened":False,"outer_labels_reopened_after_sealing":False,
        "limits":["Constructor may write training-only diagnostic/fallback artifacts; no model is fitted or evaluated.",
            "Source manifest states novelty, duplicate-group and public benchmark limitations.",
            "BLAS uses1 thread during constructor only; declared engine resources match the planned8CPU/24GiB runs."]}
    destination=output_root/"data_manifest.json"
    shared.write_new(destination,result)
    return destination


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=ROOT/"experiments/v25_subset_20261022/data/data_manifest.json")
    parser.add_argument("--output-root",type=Path,default=ROOT/".local_setup/v25_subset/contracts_r2")
    parser.add_argument("--archive",type=Path,default=ROOT/"experiments/v25_subset_20261022/baseline_v24_flat.zip")
    args=parser.parse_args();path=prepare(args.manifest,args.output_root,args.archive)
    print(str(path),shared.sha(path))
