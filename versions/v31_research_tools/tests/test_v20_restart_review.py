"""Independent restart audit; temporary synthetic files, no models or API."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_v20_agent_comparison as fixtures

r = fixtures.r


class RestartReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ComparisonTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()

    def test_new_archive_and_root_reseal_same_inputs_without_reusing_old_receipts(self):
        f = self.fixture
        f.failed_receipts()
        old_receipt_hashes = {
            str(p): r.executor.digest(p) for p in f.path.parent.rglob('harness_receipt.json')}
        fixtures.put(f.path.parent / 'infrastructure_abort.json', {
            'outer_labels_opened': False, 'status': 'infrastructure_aborted_before_outer_evaluation'})
        revised = f.root / 'revised.zip'
        with zipfile.ZipFile(revised, 'w') as archive:
            archive.writestr('solution.py', '# revised synthetic source; never executed\n')
            archive.write(fixtures.ROOT / 'official/requirements.txt', 'requirements.txt')
        args = SimpleNamespace(manifest=f.manifest, archive=revised,
            previous_archive=f.args.previous_archive, output_root=f.root / 'new_comparison')
        with patch('numpy.load') as load, patch('pandas.read_csv') as csv, redirect_stdout(io.StringIO()):
            self.assertEqual(r.freeze(args), 0)
            path = args.output_root / 'comparison_plan.json'
            plan, executions = r.verify(path)
            with self.assertRaisesRegex(ValueError, 'All 32'):
                r.completed(path, plan, executions)
        load.assert_not_called(); csv.assert_not_called()
        self.assertNotEqual(plan['archive_sha256'], f.plan['archive_sha256'])
        self.assertEqual(plan['manifest_sha256'], f.plan['manifest_sha256'])
        self.assertEqual(plan['settings_without_seed'], f.plan['settings_without_seed'])
        self.assertEqual(plan['schedule'], f.plan['schedule'])
        self.assertFalse(list(args.output_root.rglob('harness_receipt.json')))
        for seed, execution in executions.items():
            self.assertEqual(execution['cases'], f.executions[seed]['cases'])
            self.assertEqual(execution['archive_sha256'], plan['archive_sha256'])
            self.assertEqual(execution['previous_archive_sha256'], f.plan['previous_archive_sha256'])
        self.assertEqual(old_receipt_hashes, {p: r.executor.digest(p) for p in old_receipt_hashes})

    def test_interrupted_dispatcher_does_not_kill_or_retry_admitted_children(self):
        f = self.fixture
        children = [Mock(), Mock()]
        children[0].wait.side_effect = KeyboardInterrupt('synthetic coordinator-only stop')
        with patch.object(r.subprocess, 'Popen', side_effect=children) as launch, \
                patch('numpy.load') as load, self.assertRaises(KeyboardInterrupt):
            r.suite(SimpleNamespace(protocol=f.path))
        self.assertEqual(launch.call_count, 2)
        for child in children:
            child.kill.assert_not_called(); child.terminate.assert_not_called()
        load.assert_not_called()
        with patch.object(r.subprocess, 'Popen') as launch, self.assertRaises(FileExistsError):
            r.suite(SimpleNamespace(protocol=f.path))
        launch.assert_not_called()
        # A previously admitted run can still finish and seal its failure.
        job = r.schedule()[0]
        args = SimpleNamespace(protocol=f.path, case=job['case'], seed=job['seed'],
                               mode=job['mode'], cpus=job['cpus'])
        with patch.object(r.executor, 'run', side_effect=RuntimeError('synthetic child result')), \
                patch('numpy.load') as load, redirect_stdout(io.StringIO()):
            self.assertEqual(r.run(args), 1)
        load.assert_not_called()
        receipt = r.executor.read_json(f.path.parent / 'receipts' / r.job_id(job) / 'harness_receipt.json')
        self.assertTrue(receipt['completed']); self.assertTrue(receipt['failure_retained'])
        with self.assertRaises(FileExistsError):
            r.run(args)

    def test_missing_child_receipt_stops_dispatch_before_later_batch(self):
        f = self.fixture
        children = [Mock(), Mock()]
        for child in children:
            child.wait.return_value = 1
        with patch.object(r.subprocess, 'Popen', side_effect=children) as launch, \
                patch('numpy.load') as load, self.assertRaisesRegex(ValueError, 'incomplete attempt'):
            r.suite(SimpleNamespace(protocol=f.path))
        self.assertEqual(launch.call_count, 2)
        self.assertFalse((f.path.parent / 'suite_completed.json').exists())
        self.assertFalse((f.path.parent / 'evaluation_started.json').exists())
        load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
