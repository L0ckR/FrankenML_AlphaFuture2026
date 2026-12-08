"""Offline wire/body and unchanged qualification guard checks."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("_test_v41_qualifier", ROOT / "scripts/audit_v41_rev13_tools.py")
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
ARCHIVE = audit.ARCHIVE_PATH


def singleton_fixture(events, accepted):
    """Synthetic current-envelope fixture derived from one historical recipe.

    Does not alter saved bytes or claim that an old response used this envelope.
    Recipe, parent, citations and normalization digests remain unchanged.
    """
    original=copy.deepcopy(accepted['proposal_provenance'])
    response=next(e for e in events if e.get('event')=='response' and e.get('call')==original['call']
        and e.get('request_sha256')==original['request_sha256'])
    with audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41']) as (_, llm):
        parsed=llm._extract_json(response['response'])
    values=parsed['candidates'];raw=values[original['proposal_index']] if isinstance(values,list) else values
    accepted['proposal_provenance']['proposal_index']=0
    for event in events:
        if event.get('event')=='proposal_normalized' and event.get('provenance')==original:
            event['provenance']=copy.deepcopy(accepted['proposal_provenance'])
        for item in event.get('accepted',[]):
            if isinstance(item,dict) and item.get('proposal_provenance')==original:
                item['proposal_provenance']=copy.deepcopy(accepted['proposal_provenance'])
    envelope={'candidates':copy.deepcopy(raw)}
    response['response']=json.dumps(envelope,ensure_ascii=False)
    response['planner_envelope']=audit.singleton_envelope_receipt(envelope)
    return raw

class NativeWireTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.modules = audit.consumer_module().archive_modules(ARCHIVE, audit.ARCHIVE_SHA256["v41"])
        _, self.llm = self.modules.__enter__(); self.addCleanup(self.modules.__exit__, None, None, None)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-offline-only",
            "OPENAI_MODEL": "mimo-v2.6-flash", "OPENAI_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
            "FRANKEN_LLM_WIRE_POLICY": "fast_json"}, clear=True)
        self.env.start(); self.addCleanup(self.env.stop)
        self.task = {"task_type": "regression", "metric": "rmse", "research_contract": "verified_evidence_v1"}

    def fixture(self, retry=False):
        planner = self.llm.Planner(self.task, Path(self.tmp.name) / str(time.monotonic_ns()),
            time.monotonic() + 10800, loop="adaptive")
        calls = []
        async def reply(body, timeout):
            calls.append(body)
            text = '{"child":{}}' if retry and len(calls) == 1 else '{"candidates":[]}'
            return {"model": "mimo-v2.6-flash", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2}}
        with patch.object(planner, "_sdk_chat", side_effect=reply), patch.object(self.llm, "_http_request", side_effect=AssertionError("network forbidden")):
            payload = {"task": self.task, "observed_facts": [], "budget": {"max_new_candidates": 1}}
            payload["response_constraints"] = self.llm._planner_response_constraints(payload)
            payload = planner._bound_context_payload(payload, "planner")
            planner._chat("planner", payload)
        return [json.loads(line) for line in (planner.work_dir / "llm_events.jsonl").read_text().splitlines()], planner.summary()

    def proof(self, events, usage):
        return audit.native_json_wire_audit(events, self.llm, task=self.task, usage=usage)

    def test_exact_native_body_and_schema_failure_latch_are_recomputed(self):
        for retry in (False, True):
            events, usage = self.fixture(retry)
            proof = self.proof(events, usage)
            self.assertTrue(proof["passed"], proof)
            self.assertEqual(len(proof["verified_requests"]), 1)

    def test_both_digests_and_payload_are_mandatory(self):
        for key in ("request_sha256", "wire_body_sha256", "payload_sha256", "message_sha256"):
            events, usage = self.fixture()
            next(e for e in events if e["event"] == "request")[key] = "0" * 64
            self.assertFalse(self.proof(events, usage)["passed"], key)

    def test_policy_cap_deadline_and_default_reasoning_are_affirmative(self):
        for key, value in (("wire_policy_requested", "auto"), ("wire_policy_effective", "json_mode"),
                ("response_format", None), ("thinking_override_applied", False),
                ("requested_output_tokens", 16384), ("request_timeout_seconds", 121),
                ("completion_limit_parameter", "max_tokens"), ("model_requested", "other")):
            events, usage = self.fixture(); next(e for e in events if e["event"] == "request")[key] = value
            self.assertFalse(self.proof(events, usage)["passed"], key)

    def test_resealed_context_cannot_forge_original_body(self):
        events, usage = self.fixture(); context = next(e for e in events if e["event"] == "request_context")
        context["payload"]["invented"] = 1
        digest = hashlib.sha256(json.dumps(context["payload"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        context["payload_sha256"] = digest
        next(e for e in events if e["event"] == "request")["payload_sha256"] = digest
        self.assertFalse(self.proof(events, usage)["passed"])

    def test_duplicate_context_and_unbound_retry_rejected(self):
        events, usage = self.fixture(); events.append(copy.deepcopy(next(e for e in events if e["event"] == "request_context")))
        self.assertFalse(self.proof(events, usage)["passed"])
        events, usage = self.fixture(True)
        next(e for e in events if e["event"] == "response" and e["status"] == "error")["recovery_kind"] = "transient"
        self.assertFalse(self.proof(events, usage)["passed"])

    def test_summary_and_configuration_cannot_contradict_wire(self):
        events, usage = self.fixture(); usage["thinking_override_applied"] = False
        self.assertFalse(self.proof(events, usage)["passed"])
        events, usage = self.fixture(); next(e for e in events if e["event"] == "configuration")["wire_policy_default"] = "baseline"
        self.assertFalse(self.proof(events, usage)["passed"])


class InheritanceTests(unittest.TestCase):
    def test_exact_archive_and_all_historical_dependencies_remain_pinned(self):
        audit.verify_dependencies()
        self.assertIn("native_json_wire_integrity", audit.REQUIRED_CHECKS)
        self.assertIn("repair_provenance", audit.REQUIRED_CHECKS)
        self.assertIn("component_publication_integrity", audit.REQUIRED_CHECKS)
        tools = audit.private_tools(audit.ARCHIVE_SHA256["v41"])
        self.assertEqual(tools.V32_ARCHIVE_SHA256, audit.ARCHIVE_SHA256["v41"])
        with self.assertRaises(ValueError): audit.private_tools("1a3fe5fe4906dcac0a24189046eb629aa952f6481be81f05dc597b5926ee1a54")

    def test_missing_ancestry_remains_failure(self):
        row = {"trial_id": "a", "status": "ok", "worker_started": True, "training_completed": True,
            "candidate": {"parent_id": "missing"}}
        self.assertFalse(audit.selected_ancestry_audit([row], {"members": [{"trial_id": "a", "weight": 1.}]} )["passed"])

    def test_atomic_sources_really_match_successor_archive(self):
        inherited = audit._base()
        atomic = inherited.load_pinned(ROOT / "scripts/audit_v36_atomic_ensemble.py", "_test_v41_atomic")
        inventory = atomic._archive(ARCHIVE, audit.ARCHIVE_SHA256["v41"])
        self.assertEqual(len(inventory), 58)


class SavedTransformNormalizationTests(unittest.TestCase):
    def setUp(self):
        fixture = json.loads((ROOT / "experiments/v37_transport_research_20261024/cases/original_regression_call10.json").read_text())
        self.work = ROOT / Path(fixture["source_log"]).parent
        self.events = [json.loads(line) for line in (self.work / "llm_events.jsonl").read_text().splitlines()]
        self.trials = {r["trial_id"]: r for r in json.loads((self.work / "trials.json").read_text())}
        self.tools = audit.private_tools(audit.ARCHIVE_SHA256["v41"])
        _, self.modern, _ = self.tools._readers(audit.ARCHIVE_SHA256["v41"])
        self.modern._strict_intent_matches = self.modern._intent_matches

    def fixture(self, identity):
        accepted = copy.deepcopy(self.trials[identity]["candidate"])
        self.events = [json.loads(line) for line in (self.work / "llm_events.jsonl").read_text().splitlines()]
        raw = singleton_fixture(self.events, accepted)
        return raw, accepted

    def proof(self, raw, accepted, events=None):
        return audit.fitted_order_normalization_proof(raw, accepted, self.trials,
            self.events if events is None else events, self.modern, self.tools)

    def test_three_actual_order_cases_need_exact_source_receipts(self):
        for identity in ("t007_31422b5e", "t016_45c856cd", "t038_5e7c70bd"):
            raw, accepted = self.fixture(identity)
            self.assertFalse(self.modern._strict_intent_matches(raw, accepted, self.trials))
            self.assertTrue(self.proof(raw, accepted)["passed"], self.proof(raw, accepted))

    def test_missing_provenance_parent_claims_and_event_remain_failures(self):
        for mutation in ("missing", "parent", "claim", "event"):
            raw, accepted = self.fixture("t007_31422b5e"); events = copy.deepcopy(self.events)
            if mutation == "missing": accepted.pop("proposal_provenance")
            if mutation == "parent": accepted["parent_id"] = "not_observed"
            if mutation == "claim": accepted["evidence_claims"][0]["value"] = -9999
            if mutation == "event": events = [e for e in events if e.get("event") != "proposal_normalized"]
            self.assertFalse(self.proof(raw, accepted, events)["passed"], mutation)

    def test_actual_value_change_is_not_order_even_with_resealed_receipt(self):
        raw, accepted = self.fixture("t007_31422b5e"); events = copy.deepcopy(self.events)
        old = copy.deepcopy(accepted["proposal_provenance"])
        accepted["features"]["fitted_transforms"]["numeric"][0]["n_quantiles"] = 64
        accepted["proposal_provenance"]["normalized_recipe_sha256"] = self.tools.canonical_sha(
            {k:v for k,v in accepted.items() if k in self.tools._RECIPE_KEYS})
        for event in events:
            if event.get("event") == "proposal_normalized" and event.get("provenance") == old:
                event["provenance"] = copy.deepcopy(accepted["proposal_provenance"])
        self.assertFalse(self.proof(raw, accepted, events)["passed"])


class FeedbackObserverTests(unittest.TestCase):
    def test_stale_or_changed_numeric_context_is_not_feedback(self):
        path = ROOT / "scripts/observe_v41_rev4_early_chain.py"
        spec = importlib.util.spec_from_file_location("_early_feedback_stale", path)
        observer = importlib.util.module_from_spec(spec); spec.loader.exec_module(observer)
        row = {"trial_id": "t1", "score": 1.25, "utility": -1.25}
        payload = {"observed_facts": [{"fact_id": "t1:score", "value": 1.25}, {"fact_id": "t1:utility", "value": -1.25}]}
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        events = [{"event": "request_context", "call": 2, "time": 99., "payload": payload, "payload_sha256": digest},
            {"event": "request", "call": 2, "payload_sha256": digest, "request_sha256": "body"},
            {"event": "response", "call": 2, "request_sha256": "body", "status": "ok", "response_model": "mimo-v2.6-flash"}]
        self.assertEqual(observer.numeric_feedback(row, events, 1, completed_time=100.)["status"], "pending_feedback")
        events[0]["time"] = 101.
        self.assertEqual(observer.numeric_feedback(row, events, 1, completed_time=100.)["status"], "complete")
        # Re-sealing changed context bytes cannot substitute a different worker score.
        payload["observed_facts"][0]["value"] = 1.24
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        events[0]["payload_sha256"] = events[1]["payload_sha256"] = digest
        self.assertEqual(observer.numeric_feedback(row, events, 1, completed_time=100.)["status"], "pending_feedback")
        payload["observed_facts"][0]["value"] = row["score"]
        self.assertEqual(observer.numeric_feedback(row, events, 1, completed_time=100.)["status"], "pending_feedback")

    def test_numeric_values_not_trial_id_and_successful_reply_are_required(self):
        path = ROOT / "scripts/observe_v41_rev4_early_chain.py"
        spec = importlib.util.spec_from_file_location("_early_feedback_test", path)
        observer = importlib.util.module_from_spec(spec); spec.loader.exec_module(observer)
        row = {"trial_id": "t1", "score": 1.25, "utility": -1.25}
        payload = {"observed_facts": [{"fact_id": "t1:score", "value": 1.25}, {"fact_id": "t1:utility", "value": -1.25}]}
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        events = [{"event": "request_context", "call": 2, "payload": payload, "payload_sha256": digest},
            {"event": "request", "call": 2, "payload_sha256": digest, "request_sha256": "body"},
            {"event": "response", "call": 2, "request_sha256": "body", "status": "ok", "response_model": "mimo-v2.6-flash"}]
        self.assertEqual(observer.numeric_feedback(row, events, 1)["status"], "complete")
        self.assertEqual(observer.numeric_feedback(row, events, 1, completed_time=1)["status"], "pending_feedback")
        events[-1]["status"] = "error"
        self.assertEqual(observer.numeric_feedback(row, events, 1)["status"], "delivered_response_pending_or_failed")
        payload["observed_facts"][0]["value"] = 9
        self.assertEqual(observer.numeric_feedback(row, events, 1)["status"], "pending_feedback")

    def test_duplicate_score_cannot_replace_missing_utility(self):
        path = ROOT / "scripts/observe_v41_rev4_early_chain.py"
        spec = importlib.util.spec_from_file_location("_early_feedback_duplicates", path)
        observer = importlib.util.module_from_spec(spec); spec.loader.exec_module(observer)
        payload = {"observed_facts": [{"fact_id": "t1:score", "value": 1.25}] * 2}
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        events = [{"event": "request_context", "call": 2, "payload": payload, "payload_sha256": digest},
            {"event": "request", "call": 2, "payload_sha256": digest, "request_sha256": "body"},
            {"event": "response", "call": 2, "request_sha256": "body", "status": "ok", "response_model": "mimo-v2.6-flash"}]
        self.assertEqual(observer.numeric_feedback({"trial_id": "t1", "score": 1.25, "utility": -1.25}, events, 1)["status"], "pending_feedback")


class CapturedNumericOnlyNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.work = next((ROOT / "experiments/v41_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs").glob("*"))
        self.events = [json.loads(line) for line in (self.work / "llm_events.jsonl").read_text().splitlines()]
        self.trials = {r["trial_id"]: r for r in json.loads((self.work / "trials.json").read_text())}
        self.tools = audit.private_tools(audit.ARCHIVE_SHA256["v41"])
        _, self.modern, _ = self.tools._readers(audit.ARCHIVE_SHA256["v41"])
        self.modern._strict_intent_matches = self.modern._intent_matches
        self.accepted = copy.deepcopy(self.trials["t003_15c602af"]["candidate"])
        self.raw = singleton_fixture(self.events, self.accepted)

    def proof(self):
        return audit.fitted_order_normalization_proof(self.raw, self.accepted, self.trials,
            self.events, self.modern, self.tools)

    def reseal_accepted_only(self):
        old = copy.deepcopy(self.accepted["proposal_provenance"])
        self.accepted["proposal_provenance"]["normalized_recipe_sha256"] = self.tools.canonical_sha(
            {k:v for k,v in self.accepted.items() if k in self.tools._RECIPE_KEYS})
        for event in self.events:
            if event.get("event") == "proposal_normalized" and event.get("provenance") == old:
                event["provenance"] = copy.deepcopy(self.accepted["proposal_provenance"])

    def test_actual_numeric_only_missing_groups_is_exact_source_normalization(self):
        self.assertNotIn("groups", self.raw["overrides"]["features"]["fitted_transforms"])
        self.assertEqual(self.accepted["features"]["fitted_transforms"]["groups"], [])
        proof = self.proof()
        self.assertTrue(proof["passed"], proof)
        self.assertEqual(proof["rule"], "source_bound_full_fitted_transform_canonicalization")

    def test_nonempty_added_groups_still_rejected_with_resealed_normalization(self):
        self.accepted["features"]["fitted_transforms"]["groups"] = [{"by":["proto"],"columns":["smean"],"statistics":["mean"]}]
        self.reseal_accepted_only()
        self.assertFalse(self.proof()["passed"])

    def test_wrong_groups_type_still_rejected_with_resealed_normalization(self):
        self.accepted["features"]["fitted_transforms"]["groups"] = None
        self.reseal_accepted_only()
        self.assertFalse(self.proof()["passed"])

    def test_no_sorting_selected_columns_under_transform_exception(self):
        self.accepted["features"]["selected_columns"].sort()
        self.reseal_accepted_only()
        self.assertFalse(self.proof()["passed"])

    def test_numeric_value_change_still_rejected_with_resealed_normalization(self):
        self.accepted["features"]["fitted_transforms"]["numeric"][0]["n_quantiles"] = 64
        self.reseal_accepted_only()
        self.assertFalse(self.proof()["passed"])

    def test_extra_numeric_transform_still_rejected(self):
        self.accepted["features"]["fitted_transforms"]["numeric"].append({"column":"rate","kind":"quantile_normal","n_quantiles":128})
        self.reseal_accepted_only()
        self.assertFalse(self.proof()["passed"])

    def test_missing_and_forged_provenance_still_rejected(self):
        original = copy.deepcopy(self.accepted)
        self.accepted.pop("proposal_provenance")
        self.assertFalse(self.proof()["passed"])
        self.accepted = original
        self.accepted["proposal_provenance"]["resolved_recipe_sha256"] = "0" * 64
        self.assertFalse(self.proof()["passed"])

    def test_changed_parent_and_claim_still_rejected(self):
        original = copy.deepcopy(self.accepted)
        self.accepted["parent_id"] = "t001_1e7919b1"
        self.assertFalse(self.proof()["passed"])
        self.accepted = original
        self.accepted["evidence_claims"][0]["value"] += 0.01
        self.assertFalse(self.proof()["passed"])


class FullFittedProjectionTests(unittest.TestCase):
    def setUp(self):
        self.modules=audit.consumer_module().archive_modules(ARCHIVE,audit.ARCHIVE_SHA256['v41'])
        self.modules.__enter__();self.addCleanup(self.modules.__exit__,None,None,None)
        from frankenml_fitted_transforms import _validate_config
        self.production=_validate_config

    def test_all_canonical_forms_match_exact_validator_without_mutating_inputs(self):
        cases=[None,{}, {'numeric':[]},{'groups':[]},
            {'numeric':[{'column':'b','kind':'winsorize'},{'column':'a','kind':'quantile_normal'}]},
            {'numeric':[{'column':'a','kind':'winsorize','lower':0,'upper':1}]},
            {'numeric':[{'column':'a','kind':'winsorize','lower':.05}]},
            {'numeric':[{'column':'a','kind':'quantile_uniform','n_quantiles':256}]},
            {'groups':[{'by':['z','a'],'columns':['y','x']}]},
            {'groups':[{'by':['g'],'columns':['z'],'statistics':['count','mean']},
                {'by':['g'],'columns':['a'],'statistics':['mean','count']}]},
            {'numeric':[{'column':'x','kind':'winsorize'}],
             'groups':[{'by':['g'],'columns':['y'],'statistics':['deviation','std']}]},
        ]
        for value in cases:
            with self.subTest(value=value):
                original=copy.deepcopy(value)
                self.assertEqual(audit.canonical_fitted_projection(value),self.production(value))
                self.assertEqual(value,original)

    def test_explicit_values_remain_explicit_and_only_missing_defaults_expand(self):
        value={'numeric':[{'column':'x','kind':'winsorize','lower':.12,'upper':.88},
            {'column':'y','kind':'quantile_normal','n_quantiles':37}]}
        result=audit.canonical_fitted_projection(value)
        self.assertEqual(result['numeric'][0]['lower'],.12)
        self.assertEqual(result['numeric'][0]['upper'],.88)
        self.assertEqual(result['numeric'][1]['n_quantiles'],37)
        self.assertNotEqual(result,audit.canonical_fitted_projection({'numeric':[{'column':'x','kind':'winsorize'},
            {'column':'y','kind':'quantile_normal'}]}))

    def test_group_merging_preserves_exact_output_set_and_statistic_membership(self):
        value={'groups':[{'by':['z','a'],'columns':['y'],'statistics':['count','mean']},
            {'by':['a','z'],'columns':['x'],'statistics':['mean','count']}]}
        self.assertEqual(audit.canonical_fitted_projection(value),{'numeric':[],
            'groups':[{'by':['a','z'],'columns':['x','y'],'statistics':['mean','count']}]})

    def test_invalid_unknown_fields_types_duplicates_and_capacity_fail_in_both_validators(self):
        values=[{'extra':1},{'numeric':None},{'groups':None},
            {'numeric':[{'column':'x','kind':'winsorize','unknown':1}]},
            {'numeric':[{'column':'x','kind':'other'}]},
            {'numeric':[{'column':'x','kind':'winsorize','lower':True}]},
            {'numeric':[{'column':'x','kind':'winsorize','upper':float('nan')}]},
            {'numeric':[{'column':'x','kind':'winsorize','lower':.9,'upper':.1}]},
            {'numeric':[{'column':'x','kind':'quantile_normal','n_quantiles':128.0}]},
            {'numeric':[{'column':'x','kind':'quantile_normal','n_quantiles':257}]},
            {'numeric':[{'column':'x','kind':'winsorize'}]*2},
            {'groups':[{'by':['g'],'columns':['x'],'unknown':True}]},
            {'groups':[{'by':['g'],'columns':['g']}]},
            {'groups':[{'by':['g'],'columns':['x'],'statistics':['median']}]},
            {'groups':[{'by':['g'],'columns':['x'],'statistics':['mean','mean']}]},
            {'groups':[{'by':['g'],'columns':['x']}]*2},
            {'groups':[{'by':['g'],'columns':[str(x) for x in range(7)]}]},
        ]
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises((ValueError,TypeError)):audit.canonical_fitted_projection(value)
                with self.assertRaises((ValueError,TypeError)):self.production(value)


class CapturedWinsorDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.work=next((ROOT/'experiments/v41_rev3_three_hour_20261024/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs').iterdir())
        self.events=[json.loads(line) for line in (self.work/'llm_events.jsonl').read_text().splitlines()]
        self.trials={r['trial_id']:r for r in json.loads((self.work/'trials.json').read_text())}
        self.accepted=copy.deepcopy(self.trials['t008_f857000a']['candidate'])
        self.tools=audit.private_tools(audit.ARCHIVE_SHA256['v41']);_,self.modern,_=self.tools._readers(audit.ARCHIVE_SHA256['v41'])
        self.modern._strict_intent_matches=self.modern._intent_matches
        self.raw=singleton_fixture(self.events,self.accepted)

    def proof(self):
        return audit.fitted_order_normalization_proof(self.raw,self.accepted,self.trials,self.events,self.modern,self.tools)

    def reseal_accepted(self):
        old=copy.deepcopy(self.accepted['proposal_provenance'])
        self.accepted['proposal_provenance']['normalized_recipe_sha256']=self.tools.canonical_sha(
            {k:v for k,v in self.accepted.items() if k in self.tools._RECIPE_KEYS})
        for event in self.events:
            if event.get('event')=='proposal_normalized' and event.get('provenance')==old:
                event['provenance']=copy.deepcopy(self.accepted['proposal_provenance'])

    def test_exact_stopped_context_accepts_only_verified_pinned_canonicalization(self):
        self.assertFalse(self.modern._strict_intent_matches(self.raw,self.accepted,self.trials))
        proof=self.proof();self.assertTrue(proof['passed'],proof)
        self.assertEqual(proof['rule'],'source_bound_full_fitted_transform_canonicalization')
        self.assertEqual(proof['normalized_recipe_sha256'],'f857000aec38e7bdf9de22269a27d731f38fa2d27fbbe18c45d8ca82d683cf6f')

    def test_resealed_changed_bounds_columns_kinds_unknown_fields_and_params_still_fail(self):
        mutations=[lambda c:c['features']['fitted_transforms']['numeric'][0].update(lower=.02),
            lambda c:c['features']['fitted_transforms']['numeric'][0].update(upper=.98),
            lambda c:c['features']['fitted_transforms']['numeric'][0].update(column='different'),
            lambda c:c['features']['fitted_transforms']['numeric'][0].update(kind='quantile_normal'),
            lambda c:c['features']['fitted_transforms']['numeric'][0].update(unknown=1),
            lambda c:c['params'].update(num_leaves=31),
            lambda c:c.update(target_transform='log1p'),lambda c:c.update(class_weight_power=.9)]
        original=copy.deepcopy(self.accepted);events=copy.deepcopy(self.events)
        for change in mutations:
            self.accepted=copy.deepcopy(original);self.events=copy.deepcopy(events)
            change(self.accepted);self.reseal_accepted()
            self.assertFalse(self.proof()['passed'])

    def test_missing_or_forged_raw_resolved_and_normalized_provenance_remains_fail(self):
        original=copy.deepcopy(self.accepted)
        for key in ['raw_proposal_sha256','resolved_recipe_sha256','normalized_recipe_sha256','request_sha256']:
            self.accepted=copy.deepcopy(original);self.accepted['proposal_provenance'][key]='0'*64
            self.assertFalse(self.proof()['passed'],key)
        self.accepted=copy.deepcopy(original);self.accepted.pop('proposal_provenance')
        self.assertFalse(self.proof()['passed'])

    def test_validator_pin_and_exact_zip_are_required(self):
        with patch.object(audit,'FITTED_VALIDATOR_SOURCE_SHA256','0'*64):self.assertFalse(self.proof()['passed'])
        with patch.dict(audit.ARCHIVE_SHA256,{'v41':'0'*64}):self.assertFalse(self.proof()['passed'])


if __name__ == "__main__": unittest.main()
