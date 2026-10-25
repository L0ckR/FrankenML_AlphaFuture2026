"""Fixed diagnostic benchmark indices must not leak across the split."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark_release", ROOT / "scripts/benchmark_release.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class FixedSplitTests(unittest.TestCase):
    def test_fixed_split_order_is_preserved_and_marked_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.npz"
            np.savez(path, train=np.array([3, 0, 1]), holdout=np.array([4, 2]))
            train, holdout, metadata = benchmark.fixed_outer_split(path, 5)
            np.testing.assert_array_equal(train, [3, 0, 1])
            np.testing.assert_array_equal(holdout, [4, 2])
            self.assertTrue(metadata["diagnostic"])
            self.assertFalse(metadata["independent_holdout"])

    def test_invalid_indices_are_rejected_before_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.npz"
            for train, held in [([0, 1], [1, 2]), ([0, 0], [1, 2]), ([0, 1], [3]),
                                ([0], [1]), ([0., 1.], [2]), ([0, 1], [-1]),
                                ([[0, 1]], [2])]:
                with self.subTest(train=train, held=held):
                    np.savez(path, train=np.array(train), holdout=np.array(held))
                    with self.assertRaises(ValueError): benchmark.fixed_outer_split(path, 3)


if __name__ == "__main__": unittest.main()
