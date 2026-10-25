"""Verifier-only metadata contracts: no model fitting or provider traffic."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location("tabm_lifecycle_verifier", ROOT / "scripts/verify_tabm_lifecycle.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


class LifecycleVerifierContracts(unittest.TestCase):
    def test_archive_validation_precedes_member_writes(self):
        for bad in ("../escape.py", "nested/escape.py", "nested\\escape.py", "notes.txt"):
            with self.subTest(member=bad), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive = root / "release.zip"
                with zipfile.ZipFile(archive, "w") as out:
                    for name in ("solution.py", "frankenml_engine.py", "frankenml_tabm.py", bad):
                        out.writestr(name, "# controlled fixture\n")
                with self.assertRaises(ValueError):
                    verifier.extract_flat_archive(archive, root / "package")
                self.assertFalse((root / "package").exists())

    def test_flat_archive_hashes_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "release.zip"
            with zipfile.ZipFile(archive, "w") as out:
                for name in ("solution.py", "frankenml_engine.py", "frankenml_tabm.py"):
                    out.writestr(name, "# " + name)
            hashes = verifier.extract_flat_archive(archive, root / "package")
            self.assertEqual(len(hashes), 3)
            self.assertEqual(hashes["solution.py"], verifier.sha(root / "package/solution.py"))

    def test_child_environment_does_not_inherit_provider_secrets_or_study_controls(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "must-not-propagate", "PROVIDER_TOKEN": "must-not-propagate",
            "FRANKEN_MAX_TRIALS": "0", "HTTPS_PROXY": "must-not-propagate"}):
            env = verifier.clean_child_environment()
        self.assertEqual(env["OPENAI_API_KEY"], "synthetic-fixture-no-credential")
        self.assertNotIn("PROVIDER_TOKEN", env)
        self.assertNotIn("FRANKEN_MAX_TRIALS", env)
        self.assertNotIn("HTTPS_PROXY", env)
        self.assertEqual(env["FRANKEN_THREADS"], "1")

    def test_network_denial_preserves_real_asyncio_transport(self):
        program = """
import asyncio, importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
spec=importlib.util.spec_from_file_location('verifier',sys.argv[2])
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
receipt=module.deny_network_keep_local_asyncio()
async def operation(): return 37
assert asyncio.run(operation()) == 37
print(json.dumps(receipt))
"""
        result = subprocess.run([sys.executable, "-B", "-c", program, str(ROOT / "src"),
            str(ROOT / "scripts/verify_tabm_lifecycle.py")], env=verifier.clean_child_environment(),
            text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertTrue(receipt["ipv4_socket_denied"])
        self.assertTrue(receipt["ipv6_socket_denied"])
        self.assertTrue(receipt["local_socketpair_available"])

    def test_synthetic_task_loads_and_actual_planner_parses_all_transport_modes(self):
        from frankenml_engine import Engine
        from frankenml_search import sanitize
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, verifier.clean_child_environment(), clear=True):
            for kind in ("regression", "classification"):
                work = Path(temporary) / kind
                verifier.prepare_task(work, kind)
                engine = Engine(work / "task.md", time.monotonic())
                self.assertEqual(len(engine.task.X), 600)
                self.assertGreater(len(engine.confirmation_idx), 0)
                self.assertEqual(engine.task.test.sample_key.tolist()[:3], ["0009", "NA", "0012"])
                self.assertEqual(engine.task.task_type, kind)
                # Explicit synthetic metadata, never inserted into Engine's
                # actual records/successes and never a claimed model fit.
                anchor = {"trial_id": "synthetic_anchor", "candidate": sanitize({"family": "linear",
                    "params": {"alpha": 1., "C": 1.}, "features": {}, "origin": "builtin"}),
                    "status": "ok", "origin": "builtin", "score": .5, "utility": -.5,
                    "elapsed_seconds": 1., "split_hash": "synthetic_primary"}
                for mode in ("tabm", "empty", "malformed"):
                    capture = []
                    verifier.install_chat_fixture(engine.planner, anchor["trial_id"], capture, mode)
                    proposals = engine.planner.propose(engine.task.profile, [anchor], [anchor], 30.,
                        {"max_new_candidates": 1, "anchor_trial_id": anchor["trial_id"]}, evidence_key=kind + mode)
                    self.assertTrue(capture, engine.planner.planning_attempt_status())
                    self.assertTrue(all(row["fixture_kind"] == "synthetic_chat_json_not_provider_replay"
                                        for row in capture))
                    if mode == "tabm":
                        self.assertEqual(len(proposals), 1, engine.planner.planning_attempt_status())
                        self.assertEqual(proposals[0]["family"], "tabm")
                        self.assertIsNone(proposals[0]["parent_id"])
                        self.assertEqual(proposals[0]["reference_ids"], [anchor["trial_id"]])
                        self.assertTrue(proposals[0]["evidence_audit"]["passed"])
                        self.assertGreater(capture[0]["observed_fact_count"], 0)
                        self.assertEqual(proposals[0]["evidence_audit"]["claims_checked"],
                            min(2, capture[0]["observed_fact_count"]))
                    else:
                        self.assertEqual(proposals, [])
                    if mode == "malformed":
                        self.assertEqual(len(capture), 3)
                        self.assertEqual(engine.planner.planning_attempt_status()["http_successes"], 3)
                        self.assertNotIn("transport_error", engine.planner.planning_attempt_status()["failure_categories"])
                self.assertEqual(engine.records, [])
                self.assertEqual(engine.successes, [])
                self.assertFalse(engine.task.output_path.exists(), "No fit means no trained publication")


if __name__ == "__main__":
    unittest.main()
