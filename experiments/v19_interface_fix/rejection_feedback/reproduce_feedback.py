#!/usr/bin/env python3
"""Synthetic metadata-only reproduction; no API, models, real data or labels."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    sys.path.insert(0, str(source / 'src'))
    from frankenml_search import ExperimentGraph
    from frankenml_llm import Planner
    rows = []
    for toolkit in (False, True):
        for pressure in (False, True):
            env = {'FRANKEN_LLM_CONTEXT_CHARS': '8000' if pressure else '18000',
                   'FRANKEN_LLM_TOOLKIT': str(int(toolkit)),
                   'OPENAI_API_KEY':'synthetic', 'OPENAI_MODEL':'synthetic',
                   'OPENAI_BASE_URL':'https://example.invalid/v1'}
            with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=True):
                p = Planner({'task_type':'regression', 'metric':'rmse'}, Path(d),
                            time.monotonic()+60, enabled=True, loop='adaptive')
                graph = ExperimentGraph('regression','rmse','portfolio',42,'adaptive')
                proposal = copy.deepcopy(graph.drafts[0])
                parent = copy.deepcopy(proposal)
                parent['target_transform'] = 'log1p'
                proposal['parent_id'] = 'parent_1'
                history = [{'trial_id':'parent_1', 'status':'ok','origin':'builtin',
                    'score':10.,'utility':-10.,'candidate':parent}]
                graph.observe(history[0])
                graph.mark_seen(proposal)
                queue_before = graph.pending_count
                accepted = graph.enqueue([proposal])
                rejection = copy.deepcopy(graph.last_enqueue_rejections)
                # Observe does not clear the last rejection: matches the real
                # rejection -> built-in fit -> next planner sequence.
                observed = {'trial_id':'next_builtin','status':'ok','origin':'builtin',
                    'score':11.,'utility':-11.,'candidate':copy.deepcopy(graph.drafts[1])}
                graph.observe(observed)
                history.append(observed)
                persisted = graph.last_enqueue_rejections == rejection
                context = {'trial_slots_remaining':60}
                if hasattr(p, 'record_proposal_rejections'):
                    p.record_proposal_rejections(rejection, [proposal],
                        {'call':4,'request_sha256':'4'*64})
                else:
                    context['recent_proposal_rejections'] = rejection
                profile = {'schema':[{'name':('long_column_' + str(i))*15, 'dtype':'float64',
                    'role':'feature','unit':'unit'} for i in range(100)]} if pressure else {}
                payload = p._compact_payload(profile, history, history[:1],30.,context)
                encoded = json.dumps(payload, ensure_ascii=False)
                top = payload.get('recent_proposal_rejections', [])
                nested = payload.get('budget', {}).get('recent_proposal_rejections', [])
                rows.append({'toolkit':toolkit, 'pressure':pressure,
                    'maximum_context_characters':int(env['FRANKEN_LLM_CONTEXT_CHARS']),
                    'payload_characters':len(encoded),'accepted':accepted,
                    'pending_before':queue_before,'pending_after':graph.pending_count,
                    'rejection_survived_observe':persisted,
                    'top_level_feedback':top,'nested_budget_feedback_present':bool(nested),
                    'reason_delivered': 'builtin_duplicate' in encoded,
                    'fingerprint_delivered':rejection[0]['fingerprint'] in encoded,
                    'omission_metadata':payload.get('proposal_rejection_feedback')})
    report = {'scope':'Synthetic graph/parser/context only; no training, API, data or labels.',
        'source_root':str(source), 'source_sha256':{
            str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((source/'src').glob('*.py'))}, 'cases':rows}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'cases':len(rows),
        'reason_delivered':[r['reason_delivered'] for r in rows]}))


if __name__ == '__main__':
    main()
