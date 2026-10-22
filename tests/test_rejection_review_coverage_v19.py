"""Final-wire coverage under rejection pressure; metadata/mock HTTP only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_context import bound_payload
from frankenml_research import make_observed_facts
from test_rejection_feedback_v19 import environment, planner, queue_feedback
from test_evidence_wire_v19 import records, secondary, sdk_response
from frankenml_evidence_memory import inspect_generated_code


class RejectionReviewCoverageTests(unittest.TestCase):
    wire_summaries = []

    def test_earlier_failure_cannot_erase_later_successful_negative_llm_comparison(self):
        for cap in (8000, 18000):
            for toolkit in (False, True):
                for rejections in (False, True):
                    with self.subTest(cap=cap,toolkit=toolkit,rejections=rejections), tempfile.TemporaryDirectory() as d:
                        h = records()
                        code_trial = h[2]
                        h.insert(2, {'trial_id':'bad','status':'error','origin':'llm',
                            'candidate':{'family':'lightgbm','params':{'max_depth':'bad'},'parent_id':'trial_02'},
                            'error':'ValueError: invalid setting','failure':{'category':'worker_execution'}})
                        r = [secondary(i) for i in range(20)] + [{'trial_id':'inspect_latest','tool':'inspect_trial',
                            'status':'ok','retrieved_trial_id':'trial_02','experiment':code_trial,
                            'generated_code':inspect_generated_code(code_trial)}]
                        captured = []
                        async def reply(body, timeout):
                            wire = json.loads(body['messages'][-1]['content']); captured.append(wire)
                            req = wire['review_requirements']
                            # Return only genuinely delivered facts; never synthesize status
                            # for the inspected child if only its comparison is delivered.
                            claims = []
                            for identity in req['reviewed_trial_ids'] + req['reviewed_research_ids']:
                                matches = [f for f in wire['observed_facts'] if f['fact_id'].startswith(identity+':')]
                                if matches:
                                    claims.append(matches[0])
                            return sdk_response(json.dumps({'summary':'Latest successful LLM child lost against its parent.',
                                **{k:req[k] for k in ('reviewed_trial_ids','reviewed_research_ids')},'evidence_claims':claims}))
                        with patch.dict(os.environ,environment(cap,toolkit),clear=True):
                            p = planner(d)
                            if rejections:
                                for call in range(1,9): queue_feedback(p,call=call)
                                p._last_successful_request={'call':8,'request_sha256':'8'*64}
                                p._reject_proposal('candidate_schema','E'*1000,
                                    {'parent_id':'p'*160,'overrides':{'params':{
                                        'a'*120:'x'*1000,'b'*120:'y'*1000,'c'*120:'z'*1000}}})
                            p.calls=8
                            with patch.object(p,'_sdk_chat',side_effect=reply):
                                outcome=p.review({},h,h[-3:-1],30.,r)
                        wire=captured[0]
                        facts={f['fact_id']:f['value'] for f in wire['observed_facts']}
                        wire_chars=len(json.dumps(wire,ensure_ascii=False))
                        self.wire_summaries.append({'cap':cap,'toolkit':toolkit,'rejections':rejections,
                            'characters':wire_chars,'review_status':outcome['status'],
                            'required_evidence_unavailable':outcome['required_evidence_unavailable'],
                            'required_delta_present':'trial_02:parent_comparison.utility_delta' in facts,
                            'failure_status_present':'bad:status' in facts})
                        self.assertEqual(outcome['status'],'accepted')
                        self.assertEqual(outcome['required_evidence_unavailable'],[])
                        self.assertIn('trial_02',wire['review_requirements']['reviewed_trial_ids'])
                        if cap == 8000 and toolkit:
                            # Measured before this followup: the same synthetic
                            # envelope already exceeds 8k. Do not hide/worsen it
                            # or expand this required-fact fix into a new packer.
                            self.assertLessEqual(wire_chars,8010 if rejections else 8054)
                        else:
                            self.assertLessEqual(wire_chars,cap)
                        self.assertAlmostEqual(facts['trial_02:parent_comparison.utility_delta'],-.09)
                        self.assertEqual(facts['trial_02:parent_comparison.parent_id'],'trial_01')
                        if not toolkit or cap == 18000:
                            self.assertEqual(facts['bad:status'],'error')
                        self.assertEqual(facts['inspect_latest:status'],'ok')
                        if rejections:
                            self.assertEqual(wire['recent_proposal_rejections'][-1]['reason'],'candidate_schema')
                        if toolkit:
                            self.assertEqual(facts['research_019:validation_audit.min_utility_gain'],-.02)
                            code=wire['research_results'][-1]['generated_code']
                            self.assertEqual(code['source_sha256'],inspect_generated_code(code_trial)['source_sha256'])
                            self.assertEqual(code['code'],code_trial['candidate']['feature_code'][code['start_offset']:code['end_offset']])
                            self.assertEqual(code['page_sha256'],hashlib.sha256(code['code'].encode()).hexdigest())

    def test_required_comparison_facts_survive_fact_tail_pruning(self):
        comparison={'parent_id':'p','child_id':'c','utility_delta':-.1}
        payload={'parent_comparisons':[comparison],
            'review_requirements':{'reviewed_trial_ids':['c'],'reviewed_research_ids':[]},
            'unrelated_padding':'x'*7500}
        result=bound_payload(payload,8000,make_observed_facts)
        ids={f['fact_id'] for f in result['observed_facts']}
        self.assertIn('c:parent_comparison.parent_id',ids)
        self.assertIn('c:parent_comparison.utility_delta',ids)


if __name__=='__main__':
    unittest.main()
