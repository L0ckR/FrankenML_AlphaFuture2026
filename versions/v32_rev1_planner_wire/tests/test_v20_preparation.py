"""Synthetic preparation checks: no downloads, model fits or real evaluators."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import prepare_v20_holdout as prep


def workbook(first_rows, second_xml="<not-valid-xml>"):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rows = []
    for index, row in enumerate(first_rows, 1):
        cells = []
        for column, value in zip("ABCDE", row):
            if isinstance(value, str):
                cells.append(f'<c r="{column}{index}" t="inlineStr"><is><t>{value}</t></is></c>')
            else:
                cells.append(f'<c r="{column}{index}"><v>{value}</v></c>')
        rows.append(f'<row r="{index}">' + "".join(cells) + "</row>")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>' + "".join(rows) + "</sheetData></worksheet>")
        archive.writestr("xl/worksheets/sheet2.xml", second_xml)
    return output.getvalue()


class PreparationTests(unittest.TestCase):
    def test_seven_sources_new_against_all_forty_historical_cases(self):
        audit = json.loads((ROOT / "experiments/v20_holdout/novelty_audit.json").read_text())
        self.assertEqual(audit["historical_case_count"], 40)
        self.assertEqual(set(audit["candidate_case_uci_ids"]), set(prep.NAMES))
        self.assertEqual(len(prep.NAMES), 7)
        self.assertFalse(set(prep.NAMES) & set(audit["historical_case_ids"]))
        self.assertFalse(audit["candidate_id_overlap"])

    def test_pinned_immutable_helpers(self):
        self.assertEqual(prep.shared.sha(prep.shared.__file__), prep.HELPER_SHA)
        self.assertEqual(prep.shared.sha(ROOT / "scripts/prepare_v18_holdout.py"), prep.COMPONENT_SHA)

    def test_exact_predictors_remain_grouped_and_seed_is_fixed(self):
        X = pd.DataFrame({"x": np.repeat(np.arange(20), 2), "z": np.repeat(np.arange(20) % 3, 2)})
        train, test, meta = prep.split_features(X)
        self.assertFalse(np.intersect1d(prep.shared.feature_hash(X.iloc[train]), prep.shared.feature_hash(X.iloc[test])).size)
        other = prep.split_features(X)
        np.testing.assert_array_equal(train, other[0])
        np.testing.assert_array_equal(test, other[1])
        self.assertEqual(meta["seed"], 20261026)
        self.assertFalse(meta["labels_used_for_split"])
        self.assertFalse(meta["engine_seed_changes_outer"])

    def test_transitive_entity_duplicate_components_are_target_free(self):
        X = pd.DataFrame({"x": [0, 1, 1, 2, 3, 4, 5, 6]})
        entities = ["a", "a", "b", "b", "c", "d", "e", "f"]
        groups = prep.components(entities, prep.shared.feature_hash(X))
        self.assertEqual(len(set(groups[:4])), 1)
        train, test, _ = prep.split_features(X, groups)
        self.assertFalse(set(np.asarray(entities)[train]) & set(np.asarray(entities)[test]))
        with self.assertRaises(ValueError):
            prep.split_features(X, np.zeros(len(X)))

    def test_missing_class_does_not_retry_or_relabel(self):
        y = np.asarray([0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "do not retry"):
            prep.check_classes(y, np.asarray([0, 1, 2]), np.asarray([3]), [0, 1])
        np.testing.assert_array_equal(y, [0, 0, 0, 1])

    def test_farm_first_token_only_is_the_label(self):
        X, y = prep.parse_farm(b"1 ad-first 1 and -1 inside text\n-1 ad-second  another token\n")
        self.assertEqual(X.ad_text.tolist(), ["ad-first 1 and -1 inside text", "ad-second  another token"])
        self.assertEqual(y.tolist(), [1, -1])
        with self.assertRaises(ValueError):
            prep.parse_farm(b"0 invalid label\n")

    def test_sushi_orientation_and_rows_do_not_reveal_rank(self):
        a = b"100 1\n0 10 9 8 7 6 5 4 3 2 1 0\n0 10 0 1 2 3 4 5 6 7 8 9\n"
        b = b"100 1\n0 10 0 1 2 3 4 5 6 7 8 9\n0 10 9 8 7 6 5 4 3 2 1 0\n"
        first = prep.parse_sushi_orders(a, [12, 13], [12])
        changed = prep.parse_sushi_orders(b, [12, 13], [12])
        pd.testing.assert_frame_equal(first.drop(columns="relevance"), changed.drop(columns="relevance"))
        self.assertEqual(first.source_item_id.tolist(), list(range(10)))
        self.assertEqual(first.relevance.tolist(), list(range(10)))
        self.assertEqual(changed.relevance.tolist(), list(reversed(range(10))))
        self.assertEqual(set(first.source_user_id), {12})

    def test_sushi_rejects_duplicate_candidates_and_alignment_drift(self):
        with self.assertRaises(ValueError):
            prep.parse_sushi_orders(b"100 1\n0 10 0 0 2 3 4 5 6 7 8 9\n", [1], [1])
        with self.assertRaises(ValueError):
            prep.parse_sushi_orders(b"100 1\n0 10 0 1 2 3 4 5 6 7 8 9\n", [1, 2], [1])

    def test_power_reads_first_sheet_only_without_engine(self):
        data = workbook([["AT", "V", "AP", "RH", "PE"], [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        result = prep.read_first_power_sheet(data)
        self.assertEqual(result.shape, (2, 5))
        self.assertEqual(result.PE.tolist(), [5., 10.])
        # Malformed second-sheet XML is intentionally not read or parsed.

    def test_power_formula_rejected(self):
        data = workbook([["AT", "V", "AP", "RH", "PE"], [1, 2, 3, 4, 5]])
        output = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(data)) as original, zipfile.ZipFile(output, "w") as modified:
            for member in original.namelist():
                content = original.read(member)
                if "sheet1" in member:
                    content = content.replace(b'<v>5</v>', b'<f>1+4</f><v>5</v>')
                modified.writestr(member, content)
        with self.assertRaisesRegex(ValueError, "formula"):
            prep.read_first_power_sheet(output.getvalue())

    def test_synthetic_supervised_and_unlabeled_serialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            X = pd.DataFrame({"x": np.arange(20)})
            train, test, split = prep.split_features(X)
            y = np.arange(20) % 2
            meta = prep.basic_meta("Synthetic", "classification", "macro_f1", "label", "label", split)
            meta["class_labels"] = ["0", "1"]
            record = prep.save(base, "synthetic_preparation_test", X, y, train, test, meta, {},
                "Task type: classification. Primary metric: Macro-F1. Target: label. Return class labels0 and1.")
            case = Path(record["case_directory"])
            self.assertIn("label", pd.read_csv(case / "data/train.csv"))
            self.assertNotIn("label", pd.read_csv(case / "data/test.csv"))
            self.assertNotIn("evaluator", str(case.relative_to(base)))
            self.assertFalse(any(case.rglob("*.npz")))
            unsup = prep.basic_meta("Synthetic anomaly", "anomaly_detection", "roc_auc", None, "score", split.copy())
            unsup["positive_class"] = 1
            second = prep.save(base, "synthetic_anomaly_test", X, y, train, test, unsup, {},
                "Task type: unsupervised anomaly detection. Primary metric: ROC_AUC. Higher score means more anomalous.")
            for name in ("train", "test"):
                self.assertEqual(pd.read_csv(Path(second["case_directory"]) / f"data/{name}.csv").columns.tolist(), ["row_id", "x"])


if __name__ == "__main__":
    unittest.main()
