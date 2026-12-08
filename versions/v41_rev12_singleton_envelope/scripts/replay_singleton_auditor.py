"""Read-only exact qualifier replay of the two already completed live calls."""
import hashlib,importlib.util,json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('_rev12_current_auditor',ROOT/'scripts/audit_v41_rev12_tools.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
def record(p):return {'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
base=ROOT/'versions/v41_rev12_singleton_envelope/validation/live_singleton_contract_001'
rows=[]
for name in ('regression_failed_envelope_context','classification_first_planner_context'):
    path=base/name/'planner/llm_events.jsonl';events=[json.loads(line) for line in path.read_text().splitlines()]
    task=next(e['payload']['task'] for e in events if e.get('event')=='request_context')
    with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41']) as (_,planner):
        proof=audit.native_json_wire_audit(events,planner,task=task)
    tools=audit.private_tools(audit.ARCHIVE_SHA256['v41']);_,modern,_=tools._readers(audit.ARCHIVE_SHA256['v41'])
    accepted=[c for e in events if e.get('event')=='proposals' for c in e.get('accepted',[])]
    actions=[e['action'] for e in events if e.get('event')=='research_action_proposed']
    origins=[]
    for candidate in accepted+actions:
        parsed,wire,_=modern._wire(candidate['evidence_audit'],events)
        key='research_actions' if candidate in actions else 'candidates'
        origins.append({'call':wire['call'],'response_text_sha256':wire['response_text_sha256'],
            'container':key,'count':len(parsed.get(key,[])), 'planner_envelope':wire['planner_envelope']})
    rows.append({'case':name,'passed':proof['passed'] and len(origins)==1 and origins[0]['count']==1,
        'wire':proof,'origin_containers':origins,'source':record(path)})
out={'schema':'v41_rev12_singleton_auditor_live_metadata_replay_v1','status':'PASS' if all(r['passed'] for r in rows) else 'FAIL',
    'created_utc':datetime.now(timezone.utc).isoformat(),'candidate':record(audit.ARCHIVE_PATH),'auditor':record(Path(audit.__file__)),
    'cases':rows,'new_api_calls':0,'fits':0,'external_data_read':False,'full_run_qualified':False,
    'scope':'Replay of two existing live contract requests, not a new API call or measured model quality.',
    'evidence_files':[record(Path(__file__)),record(base/'summary.json')]+[r['source'] for r in rows]}
p=ROOT/'versions/v41_rev12_singleton_envelope/validation/singleton_auditor_live_replay_001.json'
with p.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({'status':out['status'],'cases':len(rows),'path':str(p),'sha256':record(p)['sha256']}))
