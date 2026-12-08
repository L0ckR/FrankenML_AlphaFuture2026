"""Append final role-bound qualifier proof without modifying the v1 closure."""
import hashlib,json,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];V=ROOT/'versions/v41_rev12_singleton_envelope'
def rec(p):return {'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
archive=ROOT/'submissions/frankenml_solution_v41_rev12_singleton_envelope_candidate_flat.zip';qualifier=ROOT/'scripts/audit_v41_rev12_tools_v2.py'
original=ROOT/'scripts/audit_v41_rev12_tools.py';oldtest=V/'tests/test_singleton_reader_auditor.py'
assert rec(original)['sha256']=='cc290341cee3de1d3a536a007a05014e6db1eaed8f01f7767e8a8e16ef9a5528'
assert rec(oldtest)['sha256']=='2b80f98e01aaf40d07b65111d96ab594c0622e4d67879a369b6b5a96cbd7ccc4'
log=V/'validation/auditor_001/all_v2_final.log';assert 'Ran 66 tests' in log.read_text() and log.read_text().rstrip().endswith('OK')
old=V/'validation/singleton_auditor_validation_001.json';oldproof=json.loads(old.read_text())
for row in oldproof['evidence_files']:assert rec(Path(row['path']))['sha256']==row['sha256']
with zipfile.ZipFile(archive) as z:inventory={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
files=[qualifier,*sorted((V/'tests_auditor_v2').glob('test_*.py')),Path(__file__),log,old,original,oldtest]
out={'schema':'v41_rev12_singleton_auditor_contract_v2','status':'PASS_AUDITOR_CONTRACT','created_utc':datetime.now(timezone.utc).isoformat(),
 'candidate':rec(archive),'source_sha256':inventory,'qualifier':rec(qualifier),'test_count':66,'test_log':rec(log),'mandatory_check_count':19,
 'supersedes':{'record':rec(old),'scope':'Use v2 qualifier for new runs; adds explicit early-reader role/schema binding. v1 record and exact producer/test bytes remain preserved, and its closure is verified.'},
 'original_hash_restoration':{'original_qualifier':rec(original),'original_singleton_test':rec(oldtest),'all_original_evidence_pins_verified':True,
 'scope':'A transient unsealed guard edit was moved to new v2 paths, then the exact patch reversed; restoration verified against the already recorded SHA256. No historical receipts changed.'},
 'checks':{**oldproof['checks'],'nonplanner_role_cannot_carry_planner_envelope':True,'successful_wire_requires_exact_role_schema':True,'legacy_ensemble_action_requires_planner_role':True},
 'api_calls':0,'fits':0,'external_data_read':False,'full_run_qualified':False,'launch_ready':False,
 'scope':'66 no-network metadata tests against exact ZIP. Historical recipe fixtures are synthetic container projections in memory; not relabelled historical API responses.',
 'evidence_files':[rec(p) for p in files]}
p=V/'validation/singleton_auditor_validation_002.json'
with p.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(rec(p)))
