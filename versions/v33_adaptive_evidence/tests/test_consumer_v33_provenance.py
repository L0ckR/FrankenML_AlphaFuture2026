"""Independent reader -> physical source -> actual delivered wire, no fits/API."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

VERSION = Path(__file__).resolve().parents[1]
REPO = VERSION.parents[1]
sys.path.insert(0, str(VERSION / "src"))
sys.path.insert(0, str(VERSION / "tests"))
from test_secondary_v33_provenance import fixture
import frankenml_evidence_memory as memory
import frankenml_llm as planner
from frankenml_context import compact_tool_result
from frankenml_research import make_observed_facts

spec = importlib.util.spec_from_file_location("v33_secondary_consumer", VERSION / "scripts/audit_v33_secondary_provenance.py")
consumer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(consumer)
READER = REPO / "scripts/v19_benchmark_adapter.py"


def bound_fixture():
    result, fits = fixture()
    trials = []
    for side in ("candidate", "baseline"):
        recipe = {"family": "lightgbm", "params": {"num_leaves": 15}, "features": {}}
        trials.append({"trial_id": side, "status": "ok", "candidate": recipe,
            "score": 2., "utility": -2., "effective_config": recipe, "semantic_fingerprint": side})
        for row in result["evaluations"][side]:
            source = next(f for f in fits if f["trial_id"] == row["fit_trial_id"])
            source.update(candidate=copy.deepcopy(recipe), purpose="secondary_validation",
                worker_started=True, semantic_fingerprint=side)
            row["source_record_sha256"] = memory.sha256(source)
    result["action"]["tool"] = "validate_recipe_pair"
    result.update(actual_model_fits=4, reused_model_fits=0, new_training_performed=True,
                  validation_plan={"folds_created": 2})
    result["diagnostics"]["validation_audit"] = {"available": True, "stability": "stable",
        "mean_utility_gain": 0., "min_utility_gain": 0., "paired_folds": 2,
        "folds": [{"fold_id": row["fold_id"], "split_hash": row["split_hash"],
            "candidate_status": "ok", "parent_status": "ok", "utility_gain": 0.,
            "candidate_score": 2., "parent_score": 2.} for row in result["evaluations"]["candidate"]]}
    return trials, [result], fits


def events_for(results):
    payload = {"research_results": [compact_tool_result(r, maximum=24000) for r in results]}
    payload["observed_facts"] = make_observed_facts(payload)
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return [{"event": "request", "call": 1, "purpose": "planner", "payload_sha256": digest,
             "evidence_summary": planner.request_evidence_summary(payload)},
            {"event": "request_context", "call": 1, "purpose": "planner", "payload_sha256": digest,
             "payload": payload}]


class ConsumerProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.trials, self.results, self.fits = bound_fixture()
        self.events = events_for(self.results)
        self.reader = consumer.pinned_reader(READER)

    def audit(self):
        return consumer.audit_records(self.trials, self.events, self.results, self.fits,
            reader=self.reader, memory=memory, planner=planner)

    def test_independent_pair_reader_and_delivered_fact_replay_preserve_raw_fail(self):
        report = self.audit()
        self.assertTrue(report["secondary_fact_integrity"]["passed"], report)
        self.assertTrue(report["research_replay_passed"], report)
        self.assertEqual(report["secondary_fact_integrity"]["verified_fact_occurrences"], 48)
        self.assertFalse(report["raw_legacy_research_audit"]["passed"])
        self.assertEqual(len(report["new_namespace_errors_independently_resolved"]), 48)
        self.assertFalse(report["historical_verdict_modified"])
        self.assertFalse(report["full_live_qualification_performed"])
        self.assertIn({"call": 1, "fact_id": "research_000:validation_audit.stability"},
                      report["raw_legacy_research_audit"]["verified_visible_facts"])

    def test_actual_wire_and_summary_are_both_required(self):
        pristine = copy.deepcopy(self.events)
        for attack in ("hash", "context", "summary", "summary_binding", "missing_context", "duplicate_request"):
            with self.subTest(attack=attack):
                self.events = copy.deepcopy(pristine)
                if attack == "hash": self.events[0]["payload_sha256"] = "0" * 64
                elif attack == "context": self.events[1]["payload"]["changed"] = True
                elif attack == "summary": self.events[0]["evidence_summary"]["observed_facts"][0]["value"] = "forged"
                elif attack == "summary_binding":
                    del self.events[0]["evidence_summary"]["research_result_evidence"][0]["temporal_history_folds"]
                elif attack == "missing_context": self.events.pop()
                else: self.events.append(copy.deepcopy(self.events[0]))
                self.assertFalse(self.audit()["secondary_fact_integrity"]["passed"])

    def test_missing_recipe_pair_or_ancestry_is_never_resolved(self):
        original = copy.deepcopy(self.trials)
        for attack in ("missing", "cycle", "baseline", "semantic_fingerprint"):
            with self.subTest(attack=attack):
                self.trials = copy.deepcopy(original)
                if attack == "missing": self.trials[0]["candidate"]["parent_id"] = "missing_parent"
                elif attack == "cycle": self.trials[0]["candidate"]["parent_id"] = "candidate"
                elif attack == "baseline": self.trials.pop()
                else: self.trials[0]["semantic_fingerprint"] = "changed"
                report = self.audit()
                self.assertFalse(report["secondary_fact_integrity"]["passed"])
                self.assertFalse(report["research_replay_passed"])
                self.assertEqual(report["new_namespace_errors_independently_resolved"], [])

    def test_source_split_and_resource_tamper_fail_even_with_refreshed_downstream_hashes(self):
        original = copy.deepcopy((self.results, self.fits))
        for attack in ("source", "split", "threads", "score", "completion"):
            with self.subTest(attack=attack):
                self.results, self.fits = copy.deepcopy(original)
                source = self.fits[0]
                if attack == "source": source["new_field"] = "modified"
                elif attack == "split": source["split_hash"] = "e" * 64
                elif attack == "threads": source["execution_settings"]["threads"] = 99
                elif attack == "score": source["score"] = .01
                else: source["training_completed"] = False
                if attack != "source":
                    self.results[0]["evaluations"]["candidate"][0]["source_record_sha256"] = memory.sha256(source)
                self.events = events_for(self.results)
                self.assertFalse(self.audit()["research_replay_passed"])

    def test_invalid_ancestry_fails_aggregate_even_when_no_secondary_fact_is_delivered(self):
        original = copy.deepcopy(self.trials)
        for parent in ("missing_parent", "candidate"):
            with self.subTest(parent=parent):
                self.trials = copy.deepcopy(original)
                # Candidate and effective_config share a fixture object: break
                # only benign candidate metadata, preserving physical recipe.
                self.trials[0]["candidate"] = copy.deepcopy(self.trials[0]["candidate"])
                self.trials[0]["candidate"]["parent_id"] = parent
                self.events = events_for(self.results)
                payload = self.events[1]["payload"]
                payload["observed_facts"] = [r for r in payload["observed_facts"] if ":secondary." not in r["fact_id"]]
                digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                self.events[0]["payload_sha256"] = self.events[1]["payload_sha256"] = digest
                self.events[0]["evidence_summary"] = planner.request_evidence_summary(payload)
                report = self.audit()
                self.assertFalse(report["independent_pair_ancestry"]["research_000"]["passed"])
                self.assertFalse(report["research_replay_passed"])
                self.assertTrue(report["secondary_fact_integrity"]["errors"])

    def test_invented_and_old_namespace_are_rejected_after_coherent_wire_rehash(self):
        for old in (False, True):
            with self.subTest(old=old):
                self.events = events_for(self.results)
                payload = self.events[1]["payload"]
                fact = next(f for f in payload["observed_facts"] if ":secondary." in f["fact_id"])
                if old: fact["fact_id"] = "research_000_f0_candidate:temporal_history.key.0.cold.rmse"
                else: fact["value"] = "false_value"
                digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                self.events[0]["payload_sha256"] = self.events[1]["payload_sha256"] = digest
                self.events[0]["evidence_summary"] = planner.request_evidence_summary(payload)
                self.assertFalse(self.audit()["research_replay_passed"])

    def test_strict_input_and_archive_binding(self):
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.assertRaises(ValueError): consumer.strict_json(text)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as zipped: zipped.writestr("../evil.py", "")
            with self.assertRaises(ValueError):
                with consumer.archive_modules(archive, consumer.file_sha(archive)): pass
            with self.assertRaises(ValueError):
                with consumer.archive_modules(archive, "0" * 64): pass
            reader = root / "reader.py"; reader.write_text(READER.read_text() + "\n# drift\n")
            with self.assertRaises(ValueError): consumer.pinned_reader(reader)

    def test_exact_zip_cli_consumes_saved_artifacts_additively(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); work = root / "work"; work.mkdir()
            archive = root / "candidate.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                for path in sorted((VERSION / "src").glob("*.py")): zipped.write(path, path.name)
            for name, value in (("trials.json", self.trials), ("research_results.json", self.results)):
                (work / name).write_text(json.dumps(value))
            (work / "llm_events.jsonl").write_text("\n".join(json.dumps(row) for row in self.events) + "\n")
            for fit in self.fits:
                path = work / "research_fits" / fit["trial_id"] / "evidence.json"
                path.parent.mkdir(parents=True); path.write_text(json.dumps(fit))
            before = {str(p): consumer.file_sha(p) for p in work.rglob("*") if p.is_file()}
            output = root / "new_report.json"
            args = ["--work", str(work), "--archive", str(archive), "--expected-sha256", consumer.file_sha(archive),
                    "--reader", str(READER), "--output", str(output)]
            self.assertEqual(consumer.main(args), 0)
            report = json.loads(output.read_text())
            self.assertTrue(report["research_replay_passed"])
            self.assertEqual(before, {str(p): consumer.file_sha(p) for p in work.rglob("*") if p.is_file()})
            with self.assertRaises(ValueError): consumer.main(args)
            args[-1] = str(work / "forbidden_new_report.json")
            with self.assertRaises(ValueError): consumer.main(args)


if __name__ == "__main__":
    unittest.main()
