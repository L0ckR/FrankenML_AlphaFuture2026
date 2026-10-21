"""Small source-boundary checks; no API, numerical arrays, or model fitting."""
import argparse
import json
from pathlib import Path
import time
import unittest

import package_submission_v4 as package


class SourceBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = (package.ROOT / "benchmarks/release_source_v3/solution.py").read_bytes()
        cls.after = (package.ROOT / "validation/submission_cli_v4/overlay/solution.py").read_bytes()

    def test_reviewed_overlay_passes_both_ast_and_bytes(self):
        checks = package.prove_cli_only(self.before, self.after)
        self.assertTrue(checks)
        self.assertTrue(all(checks.values()))

    def test_timer_change_rejected(self):
        altered = self.after.replace(b"START = time.monotonic()", b"START = time.monotonic() + 1", 1)
        with self.assertRaises(package.previous.ReleaseError):
            package.prove_cli_only(self.before, altered)

    def test_equivalent_but_unreviewed_supervisor_bytes_rejected(self):
        altered = self.after.replace(b"peak_mb = 0.", b"peak_mb = 0.0", 1)
        with self.assertRaises(package.previous.ReleaseError):
            package.prove_cli_only(self.before, altered)

    def test_second_argument_as_task_rejected(self):
        altered = self.after.replace(b"sys.argv[1] if len(sys.argv) > 1", b"sys.argv[2] if len(sys.argv) > 2", 1)
        with self.assertRaises(package.previous.ReleaseError):
            package.prove_cli_only(self.before, altered)

    def test_added_cli_environment_mutation_rejected(self):
        altered = self.after.replace(b"    conf = Config.from_env()", b"    os.environ['FRANKEN_LLM'] = '0'\n    conf = Config.from_env()", 1)
        with self.assertRaises(package.previous.ReleaseError):
            package.prove_cli_only(self.before, altered)

    def test_child_execution_change_rejected(self):
        altered = self.after.replace(b"start_new_session=True", b"start_new_session=False", 1)
        with self.assertRaises(package.previous.ReleaseError):
            package.prove_cli_only(self.before, altered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SourceBoundaryTests))
    report = {"status": "passed" if result.wasSuccessful() else "failed", "tests_run": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "wall_seconds": time.monotonic() - started, "api_calls": 0, "model_training_runs": 0,
              "test_source_sha256": package.previous.digest(Path(__file__)),
              "packager_sha256": package.previous.digest(Path(package.__file__))}
    if args.output:
        package.release.atomic_json(args.output, report, exclusive=True)
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 2


if __name__ == "__main__":
    raise SystemExit(main())
