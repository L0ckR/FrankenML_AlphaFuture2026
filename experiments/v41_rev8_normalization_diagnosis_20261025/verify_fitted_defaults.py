"""Read-only exact-ZIP replay of captured winsorization defaults; no fits/API."""
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import audit_v41_rev3_tools as audit


def record(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    work=next((ROOT/'experiments/v41_rev3_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs').iterdir())
    trials=json.loads((work/'trials.json').read_text())
    events=[json.loads(x) for x in (work/'llm_events.jsonl').read_text().splitlines()]
    accepted=json.loads((work/'trials/t008_f857000a/candidate.json').read_text())
    indexed={x['trial_id']:x for x in trials}
    tools=audit.private_tools(audit.ARCHIVE_SHA256['v41']);_,modern,_=tools._readers(audit.ARCHIVE_SHA256['v41'])
    modern._strict_intent_matches=modern._intent_matches
    parsed,wire,facts=modern._wire(accepted['evidence_audit'],events)
    raw=parsed['candidates'][accepted['proposal_provenance']['proposal_index']]
    current=audit.fitted_order_normalization_proof(raw,accepted,indexed,events,modern,tools)
    assert current['passed'] is False
    resolved=tools._resolved_recipe(raw,indexed,modern)
    normalized={k:v for k,v in accepted.items() if k in tools._RECIPE_KEYS}
    original=resolved['features']['fitted_transforms']
    expected=copy.deepcopy(original);expected.setdefault('numeric',[]);expected.setdefault('groups',[])
    changes=[]
    for spec in expected['numeric']:
        assert spec['kind']=='winsorize' and set(spec)<={'column','kind','lower','upper'}
        for key,default in [('lower',.01),('upper',.99)]:
            if key not in spec:
                spec[key]=default;changes.append({'column':spec['column'],'path':key,'source':'absent','default':default})
    expected['numeric'].sort(key=lambda s:(s['column'],s['kind']))
    projected=copy.deepcopy(resolved);projected['features']['fitted_transforms']=expected
    assert modern.exact(projected,normalized)
    receipt=accepted['proposal_provenance']
    assert receipt['raw_proposal_sha256']==tools.canonical_sha(raw)
    assert receipt['resolved_recipe_sha256']==tools.canonical_sha(resolved)
    assert receipt['normalized_recipe_sha256']==tools.canonical_sha(normalized)
    assert modern._claims(accepted,facts)
    mirrors=[e for e in events if e.get('event')=='proposal_normalized' and modern.exact(e.get('provenance'),receipt)]
    assert len(mirrors)==1
    with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41']) as (_,planner):
        from frankenml_fitted_transforms import _validate_config
        from frankenml_context import resolve_recipe_override
        assert modern.exact(_validate_config(original),expected)
        actual_resolved=resolve_recipe_override(copy.deepcopy(raw),list(indexed.values()))
        actual=planner.sanitize_candidate(actual_resolved)
        assert modern.exact({k:v for k,v in actual.items() if k in tools._RECIPE_KEYS},normalized)
        negative=[]
        for name,change in [('changed_bound',lambda c:c['features']['fitted_transforms']['numeric'][0].update(lower=.02)),
                ('changed_parameter',lambda c:c['params'].update(num_leaves=31)),
                ('changed_column',lambda c:c['features']['fitted_transforms']['numeric'][0].update(column='different'))]:
            forged=copy.deepcopy(normalized);change(forged)
            assert not modern.exact(projected,forged);negative.append({'case':name,'rejected':True})
        explicit=copy.deepcopy(original);explicit['numeric'][0]['lower']=.05
        assert _validate_config(explicit)['numeric'][1]['lower']==.05
        negative.append({'case':'explicit_requested_bound_preserved','passed':True})
    source=ROOT/'versions/v41_rev8_temporal_admission/src'
    result={'schema':'v41_rev8_independent_winsor_default_diagnosis_v1','status':'CONFIRMED_OBSERVER_FALSE_POSITIVE',
        'archive_sha256':audit.ARCHIVE_SHA256['v41'],'trial_id':'t008_f857000a','wire':wire,
        'current_adapter_result':current,'raw_fitted_transforms':original,'production_normalized_fitted_transforms':expected,
        'independently_projected_recipe_equals_accepted':True,'exact_zip_validator_reproduces_projection':True,
        'exact_zip_resolver_sanitizer_reproduces_accepted_recipe':True,'all_three_provenance_hashes_verified':True,
        'unique_matching_normalization_event':True,'evidence_citations_verified':True,'inserted_defaults':changes,
        'negative_tests':negative,'recommended_scope':'A new source-bound observer may recognize absent winsorize lower=.01 and upper=.99 plus existing ordering/empty-list rules. Do not allow arbitrary changed values, explicit bound replacement, ancestry or provenance omission.',
        'evidence_files':[record(__file__),record(audit.__file__),record(audit.ARCHIVE_PATH),record(source/'frankenml_fitted_transforms.py'),record(source/'frankenml_candidates.py'),record(work/'llm_events.jsonl'),record(work/'trials.json'),record(work/'trials/t008_f857000a/candidate.json')],
        'api_calls':0,'fits':0,'external_data_read':False,'frozen_files_modified':False}
    output=Path(__file__).with_name('independent_default_normalization_review.json')
    output.open('x').write(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'report':record(output),'current_reason':current['reason'],'defaults':len(changes),'negative_tests':len(negative)}))


if __name__=='__main__':main()
