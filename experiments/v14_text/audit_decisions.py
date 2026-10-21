"""Read completed inner-run evidence; never fit models or open evaluator arrays."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/v14_text"


def read(path):
    return json.loads(path.read_text())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    protocol = read(BASE / "holdout/protocol.json")
    evidence = BASE / "evidence/holdout/adaptive/youtube_spam"
    report = read(evidence / "report.json")
    offline = read(BASE / "evidence/holdout/offline/youtube_spam/report.json")
    assert report["status"] == offline["status"] == "completed"
    trials = read(evidence / "trials.json")
    records = {row["trial_id"]: row for row in trials}
    events = [json.loads(line) for line in (evidence / "llm_events.jsonl").read_text().splitlines()]
    requests = {event["call"]: event for event in events if event["event"] == "request"}
    responses = {event["call"]: event for event in events if event["event"] == "response"}
    parent, failed, child, noop = [records[name] for name in (
        "t001_f799a79d", "t003_9162fe3e", "t004_dcfecf7e", "t006_facbc827")]
    accepted_codes = [event for event in events if event["event"] == "feature_code"
                      and event.get("candidate", {}).get("feature_code")]
    code = json.loads(responses[5]["response"])["feature_code"]
    code_chain = (code == child["candidate"]["feature_code"]
                  == accepted_codes[0]["candidate"]["feature_code"])
    code_hash = sha(code.encode())
    work = Path(report["run_directory"])
    with np.load(work / "trials" / parent["trial_id"] / "predictions.npz", allow_pickle=False) as data:
        original_prediction = data["valid_pred"]
    with np.load(work / "trials" / noop["trial_id"] / "predictions.npz", allow_pickle=False) as data:
        noop_prediction = data["valid_pred"]
    predictions_equal = np.array_equal(original_prediction, noop_prediction)
    with zipfile.ZipFile(protocol["archive"]) as archive:
        text_source = archive.read("frankenml_text.py").decode()
    default_proof = '_integer(self.config, "text_min_df", 2, 1, 50)' in text_source
    comparison = requests[6]["evidence_summary"]["parent_comparisons"][0]
    model_keys = ("family", "params", "features", "target_transform", "class_weight_power")
    same_model = all(parent["candidate"].get(key) == child["candidate"].get(key) for key in model_keys)
    selected = {member["trial_id"] for member in report["submission_provenance"]["members"]}
    selected_llm = [identity for identity in selected if records[identity]["origin"] == "llm"]
    body_retry_equal = all(requests[2][key] == requests[3][key]
                           for key in ("payload_sha256", "message_sha256", "request_sha256"))
    code_training = bool(child["feature_executed"] and child["feature_applied"]
                         and child["training_completed"])
    failures_observed = (responses[2]["http_status"] == 503
                         and responses[3]["exception_type"] == "TimeoutError")
    generated_drop = child["score"] - parent["score"]
    feedback_valid = (comparison["parent_id"] == parent["trial_id"]
                      and comparison["child_id"] == child["trial_id"]
                      and comparison["utility_delta"] == generated_drop)
    checks = {
        "transport_errors_are_measured": failures_observed,
        "transport_retry_same_request": body_retry_equal and requests[3]["retry"] == 1,
        "failed_feature_request_never_trained": not failed["training_started"] and failed["score"] is None,
        "failed_trial_in_next_planner_payload": any(row["trial_id"] == failed["trial_id"] and row["status"] == "failed"
                                                     for row in requests[4]["evidence_summary"]["trial_evidence"]),
        "successful_code_response_acceptance_training_chain": code_chain and code_training,
        "code_hash_matches_training_evidence": code_hash == child["feature_code_sha256"],
        "same_parent_model_and_split": same_model and child["split_hash"] == parent["split_hash"],
        "three_new_columns_observed": child["feature_delta"]["added_columns"] == ["url_like_cnt", "handle_like_cnt", "bracket_cnt"],
        "measured_deterioration_sent_to_planner": feedback_valid and generated_drop < 0,
        "planner_explicitly_acknowledged_deterioration": "-0.0082" in noop["candidate"]["hypothesis"],
        "effective_default_noop_verified": default_proof and predictions_equal,
        "selected_members_exclude_llm_proposals": not selected_llm,
        "final_submission_identical_to_offline": report["submission_provenance"]["csv_sha256"] == offline["submission_provenance"]["csv_sha256"],
    }
    timeline = [{"call": call, "purpose": event["purpose"], "retry": event["retry"],
                 "status": responses[call]["status"], "http_status": responses[call].get("http_status"),
                 "exception_type": responses[call].get("exception_type"),
                 "elapsed_seconds": responses[call]["elapsed_seconds"]}
                for call, event in requests.items()]
    audit = {
        "scope": "Decision semantics of the completed v14 text run, using recorded public rationale and inner evidence only",
        "evidence_checks_passed": all(checks.values()), "checks": checks, "calls": timeline,
        "source_archive_sha256": protocol["archive_sha256"],
        "input_evidence_sha256": {name: sha((evidence / name).read_bytes()) for name in ("trials.json", "llm_events.jsonl", "report.json")},
        "recovery": {
            "sequence": "Feature hypothesis; coder HTTP503; same-request retry times out; feature trial marked untrained; planner sees failure and proposes shorter regex features; later coder succeeds",
            "execution_repair_observed": False,
            "transport_recovery_observed": True,
            "rationale_error": "Planner called missing code a validation/complexity failure. No source reached AST validation: actual preceding errors were HTTP503 and timeout. Successful retry does not establish that simplifying the feature request fixed those provider failures.",
        },
        "generated_feature_trial": {
            "trial_id": child["trial_id"], "parent_id": parent["trial_id"], "code_sha256": code_hash,
            "added_columns": child["feature_delta"]["added_columns"],
            "changed_original_columns": child["feature_delta"]["changed_original_columns"],
            "training_rows": child["actual_training_rows"], "training_target_rows": child["actual_training_target_rows"],
            "source_columns_before": child["feature_delta"]["columns_before"],
            "source_columns_after": child["feature_delta"]["columns_after"],
            "encoded_numeric_columns": child["metadata"]["text_encoding"]["numeric_columns"],
            "parent_inner_auc": parent["score"], "child_inner_auc": child["score"], "delta": generated_drop,
            "parent_missed_spam": parent["diagnostics"]["per_class"][1]["error_count"],
            "child_missed_spam": child["diagnostics"]["per_class"][1]["error_count"],
            "feedback_call": 6, "selected_weight": 0.0,
            "interpretation": "Generated code really changed the representation and trained, but both its primary inner AUC and its stated missed-spam diagnostic worsened. This is adaptive inner evidence, not an independent causal estimate.",
        },
        "followup_proposal": {
            "trial_id": noop["trial_id"], "parent_id": parent["trial_id"],
            "claimed_change": "Prune rare n-grams by setting text_min_df=2",
            "effective_change": "None: frozen encoder already defaults to text_min_df=2",
            "trained": noop["training_completed"], "same_vocabulary_sizes": parent["metadata"]["text_encoding"]["vocabulary_sizes"] == noop["metadata"]["text_encoding"]["vocabulary_sizes"],
            "validation_predictions_exactly_equal": predictions_equal,
            "maximum_prediction_difference": float(np.max(np.abs(original_prediction - noop_prediction))),
            "inner_auc": noop["score"], "selected_weight": 0.0,
            "later_llm_analysis_observed": False,
            "limitation": "Raw candidate fingerprint novelty does not establish an effective new model; this trained proposal is a semantic no-op. Budget gating prevented a later planner call from evaluating this result.",
        },
        "selection": {
            "members": report["submission_provenance"]["members"],
            "llm_direct_weight": 0.0, "llm_generated_code_weight": 0.0,
            "submission_identical_to_offline": checks["final_submission_identical_to_offline"],
            "inner_auc": report["selection"]["score"],
            "interpretation": "Selection retained the same built-in ensemble as offline. The run demonstrates generated text code and feedback-driven rejection of deterioration, but no final quality gain from LLM proposals.",
        },
        "budget": {key: report["llm_usage"][key] for key in ("calls", "successful_calls", "completion_tokens_observed", "calls_without_complete_usage", "output_budget_charged", "max_output_tokens", "wall_seconds")},
        "limitations": [
            "Text-length slices and classifier confusion counts support hypothesis generation but do not establish the LLM's proposed causal explanation.",
            "Whole-comment uniqueness does not prove that word/character n-grams are unseen; the default minimum document frequency already removes singleton n-grams.",
            "Only one of two trained LLM candidates changes the effective representation. The third attempted LLM candidate never receives code and is not trained.",
            "The output budget gates later requests; provider-controlled response sizes can overshoot it. Observed output 19721 plus conservative unknown-usage charges 5200 totals 24921 against limit 24000.",
        ],
        "evaluator_arrays_opened": False, "outer_scores_read": False, "api_calls_made": 0, "models_fitted": 0,
        "audit_script_sha256": sha(Path(__file__).read_bytes()),
    }
    destination = BASE / "decision_audit.json"
    destination.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"evidence_checks_passed": audit["evidence_checks_passed"],
                      "generated_feature_inner_delta": generated_drop,
                      "followup_is_semantic_noop": checks["effective_default_noop_verified"],
                      "selected_llm_weight": 0.0}))


if __name__ == "__main__":
    main()
