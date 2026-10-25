import io
from pathlib import Path
import sys
import tarfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_v26_holdout as prep


class PreparationTests(unittest.TestCase):
    def test_sample_and_split_depend_only_on_predictors_and_preserve_duplicates(self):
        frame = pd.DataFrame(np.repeat(np.arange(200).reshape(100, 2), 2, axis=0))
        train, test, groups = prep.sgemm_partition(frame, maximum_groups=40)
        self.assertEqual((len(train), len(test)), (64, 16))
        self.assertFalse(set(groups[train]) & set(groups[test]))
        self.assertEqual(len(set(groups[np.r_[train, test]])), 40)
        a, b, _ = prep.sgemm_partition(frame, maximum_groups=40)
        np.testing.assert_array_equal(train, a)
        np.testing.assert_array_equal(test, b)

    def test_source_row_order_does_not_change_group_membership(self):
        frame = pd.DataFrame(np.arange(200).reshape(100, 2))
        train, test, groups = prep.sgemm_partition(frame, maximum_groups=40)
        a, b, reversed_groups = prep.sgemm_partition(frame.iloc[::-1], maximum_groups=40)
        self.assertEqual(set(groups[train]), set(reversed_groups[a]))
        self.assertEqual(set(groups[test]), set(reversed_groups[b]))

    def test_cleanup_removes_header_quotes_and_signature_without_fitted_transform(self):
        value = 'From: secret@example.org\nSubject: Label leakage\n\nActual body\n> quoted target\n--\nSignature'
        self.assertEqual(prep.clean_message(value).strip(), 'Actual body')

    @staticmethod
    def archive(names):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w:gz') as stream:
            for name, value in names:
                encoded = value.encode('latin1')
                item = tarfile.TarInfo(name); item.size = len(encoded)
                stream.addfile(item, io.BytesIO(encoded))
        return buffer.getvalue()

    def test_official_partition_and_labels_preserved_no_path_predictor(self):
        frames = prep.read_news(self.archive([
            ('20news-bydate-test/sci.space/123', 'From: x\n\nCaf\xe9 test'),
            ('20news-bydate-train/rec.autos/456', 'Subject: x\n\nTraining body')]))
        self.assertEqual(frames['test'].to_dict('records'), [{'message': 'Café test', 'topic': 'sci.space'}])
        self.assertEqual(list(frames['train']), ['message', 'topic'])

    def test_unexpected_archive_paths_fail_closed(self):
        for name in ('../outside', '20news-bydate-train/alien/123', '20news-bydate-test/sci.space/file.txt'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                prep.read_news(self.archive([(name, '\n\ntext')]))

    def test_duplicate_purge_preserves_all_official_test_including_empty(self):
        keep, train, test = prep.helper().question_partition(['Train only', ' TEST ', ''], ['test', ''])
        self.assertEqual(keep.tolist(), [0])
        self.assertEqual(len(test), 2)
        self.assertFalse(set(train[keep]) & set(test))


if __name__ == '__main__': unittest.main()
