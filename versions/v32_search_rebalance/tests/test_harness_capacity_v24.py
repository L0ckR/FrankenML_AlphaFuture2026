"""Metadata-only time-policy capacity tests; no API, datasets or model fits."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_harness import (HarnessJournal, MAX_LIFECYCLE_INTERVALS,
    MAX_OBSERVATION_BYTES, MAX_PRIMARY_RECORDS, Observation, _ancestry,
    _index, freeze_observation, revalidate_reply)


CONTEXT = {"task_type": "regression", "metric": "rmse", "task_metadata": {}}


def records(count, *, chain=False):
    result = []
    for i in range(count):
        candidate = {"family": "lightgbm", "params": {"num_leaves": 31}, "features": {}}
        if chain and i:
            candidate["parent_id"] = f"t{i - 1}"
        result.append({"trial_id": f"t{i}", "status": "ok", "split_hash": "primary",
            "score": 1., "utility": -1., "candidate": candidate, "origin": "builtin"})
    return result


def freeze(history):
    return freeze_observation({"private_marker": "DO_NOT_EXPORT"}, history,
        [history[-1]["trial_id"]], [], split_hash="primary", **CONTEXT)


class CapacityTests(unittest.TestCase):
    def test_full_emergency_history_keeps_every_identity_without_raw_profile(self):
        history = records(MAX_PRIMARY_RECORDS)
        snapshot = freeze(history)
        value = snapshot.as_dict()
        self.assertEqual(len(value["history_record_hashes"]), MAX_PRIMARY_RECORDS)
        self.assertIn("t0", value["history_record_hashes"])
        self.assertIn(f"t{MAX_PRIMARY_RECORDS - 1}", value["history_record_hashes"])
        self.assertGreater(len(snapshot.payload_json.encode()), 524288)
        self.assertLess(len(snapshot.payload_json.encode()), MAX_OBSERVATION_BYTES)
        self.assertNotIn("DO_NOT_EXPORT", snapshot.payload_json)
        with self.assertRaisesRegex(ValueError, "Bounded primary history"):
            freeze(history + records(1))

    def test_long_ancestry_is_complete_and_revalidated_without_recursion(self):
        history = records(1200, chain=True)
        snapshot = freeze(history)
        self.assertEqual(len(snapshot.as_dict()["parents"]), len(history))
        candidate = {"family": "lightgbm", "params": {"num_leaves": 47},
                     "features": {}, "parent_id": "t1199"}
        result = revalidate_reply(snapshot, candidate, history, [],
            profile={"private_marker": "DO_NOT_EXPORT"}, split_hash="primary", **CONTEXT)
        self.assertTrue(result["accepted"], result)
        changed = copy.deepcopy(history)
        changed[0]["candidate"]["params"]["num_leaves"] = 63
        result = revalidate_reply(snapshot, candidate, changed, [],
            profile={"private_marker": "DO_NOT_EXPORT"}, split_hash="primary", **CONTEXT)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "parent_or_ancestor_identity_changed")

    def test_deep_cycles_unknowns_and_reference_overflow_still_reject(self):
        for invalid in ("cycle", "unknown", "references"):
            with self.subTest(invalid=invalid):
                history = records(300, chain=True)
                if invalid == "cycle":
                    history[0]["candidate"]["parent_id"] = "t299"
                elif invalid == "unknown":
                    history[0]["candidate"]["parent_id"] = "not_observed"
                else:
                    history[0]["candidate"]["reference_ids"] = ["t1"] * 17
                with self.assertRaises(ValueError):
                    freeze(history)

    def test_iterative_walk_handles_shared_references_and_maximum_bound(self):
        history = records(MAX_PRIMARY_RECORDS, chain=True)
        indexed = _index(history)
        history[-1]["candidate"]["reference_ids"] = ["t0", "t2", "t0"]
        self.assertEqual(len(_ancestry([history[-1]["trial_id"], "t2"], indexed)), MAX_PRIMARY_RECORDS)
        indexed["overflow"] = {"candidate": {"parent_id": history[-1]["trial_id"]}}
        with self.assertRaisesRegex(ValueError, "Ancestry exceeds"):
            _ancestry(["overflow"], indexed)

    def test_observation_byte_limit_remains_strict(self):
        encoded = json.dumps({"schema_version": 1, "padding": "x" * MAX_OBSERVATION_BYTES},
                             sort_keys=True, separators=(",", ":"))
        with self.assertRaisesRegex(ValueError, "Observation exceeds"):
            Observation(encoded, hashlib.sha256(encoded.encode()).hexdigest())

    def test_lifecycle_covers_all_emergency_work_and_rejects_duplicates(self):
        journal = HarnessJournal(clock=lambda: 1.)
        for i in range(MAX_LIFECYCLE_INTERVALS):
            identifier = f"work{i}"
            journal.start("model", identifier)
            journal.finish("model", identifier, "ok")
        self.assertEqual(journal.summary()["completed_intervals"], MAX_LIFECYCLE_INTERVALS)
        with self.assertRaisesRegex(ValueError, "Duplicate execution"):
            journal.start("model", "work0")
        with self.assertRaisesRegex(ValueError, "Bounded lifecycle capacity"):
            journal.start("http", "overflow")

    def test_active_interval_capacity_and_failed_admission_do_not_consume_id(self):
        journal = HarnessJournal(clock=lambda: 1.)
        for i in range(16):
            journal.start("model", f"work{i}")
        with self.assertRaisesRegex(ValueError, "Bounded lifecycle capacity"):
            journal.start("http", "waiting")
        journal.finish("model", "work0", "failed")
        journal.start("http", "waiting")
        with self.assertRaisesRegex(ValueError, "Duplicate execution"):
            journal.start("http", "waiting")


if __name__ == "__main__":
    unittest.main()
