"""Record executed no-fit qualifier checks with literal current source pins."""
import hashlib,json,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];V=ROOT/'versions/v41_rev12_singleton_envelope'
def rec(p):return {'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
archive=ROOT/'submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip'
assert rec(archive)['sha256']=='26621e6958997398450400ec398f53392a7ad676d8461a2de90d66f8a218cf02'
logs=[(V/'validation/auditor_001/atomic_cleaning_singleton_final.log',33),(V/'validation/auditor_001/fitted_final.log',31)]
for p,n in logs:assert f'Ran {n} tests' in p.read_text() and p.read_text().rstrip().endswith('OK')
files=[ROOT/'scripts/audit_v41_rev12_tools.py',*sorted((V/'tests').glob('test_*auditor.py')),V/'tests/test_fitted_canonicalization.py',V/'scripts/replay_singleton_auditor.py',Path(__file__),V/'validation/singleton_auditor_live_replay_001.json']+[p for p,_ in logs]
with zipfile.ZipFile(archive) as z:inventory={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
p=V/'validation/singleton_auditor_validation_001.json'
out={'schema':'v41_rev12_singleton_auditor_contract_v1','status':'PASS_AUDITOR_CONTRACT','created_utc':datetime.now(timezone.utc).isoformat(),
 'candidate':rec(archive),'source_sha256':inventory,'qualifier':rec(ROOT/'scripts/audit_v41_rev12_tools.py'),
 'test_count':64,'test_groups':[{'count':n,'log':rec(p)} for p,n in logs], 'mandatory_check_count':19,
 'exact_live_metadata_replay':rec(V/'validation/singleton_auditor_live_replay_001.json'),
 'checks':{'strict_singleton_container_projection':True,'exact_source_validator_and_receipt_agreement':True,
 'raw_provider_bytes_hashes_index_preserved':True,'ordinary_tabm_family_transfer_and_ensemble_readers':True,
 'cleaning_fitted_and_following_coder_provenance_preserved':True,'repair_coder_review_nonplanner_roots_unchanged':True,
 'max_one_decision_and_no_retry_after_failure':True,'missing_forged_receipt_rejected':True,'historical_source_inventory_unchanged':True},
 'api_calls':0,'fits':0,'external_data_read':False,'full_run_qualified':False,'launch_ready':False,
 'scope':'Current archive metadata-contract checks only. Historical recipe fixtures are explicitly projected in memory into new synthetic singleton envelopes; no historical wire is relabelled. Two current live calls are read-only replayed, not reissued. Prior rev11 failed live receipt remains unchanged.',
 'evidence_files':[rec(x) for x in files]}
with p.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(rec(p)))
