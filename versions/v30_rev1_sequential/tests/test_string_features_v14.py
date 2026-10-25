"""String operations must work without permitting batch-dependent features."""
import sys
import tempfile
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_llm import validate_feature_code
from frankenml_sandbox import transform_features_isolated


SAFE = '''def transform(X):
    Y = X.copy()
    pattern = "|".join(["a", "b"])
    text = Y["text"].fillna("").astype(str)
    Y["letter_count"] = text.str.count(pattern)
    Y["joined"] = text.str.split().str.join("-")
    return Y
'''


class StringFeatureTests(unittest.TestCase):
    def test_string_operations_run_isolated_and_are_batch_independent(self):
        self.assertEqual(validate_feature_code(SAFE), (True, 'ok'))
        a = pd.DataFrame({'text': ['a b', None, 'b cab']}, index=[7, 2, 4])
        b = pd.DataFrame({'text': ['bab', 'none']}, index=[9, 10])
        with tempfile.TemporaryDirectory() as work:
            result = transform_features_isolated(SAFE, [a, b], timeout_seconds=20,
                memory_mb=1500, threads=1, work_dir=Path(work))
        self.assertEqual(result['status'], 'ok', result.get('error'))
        self.assertTrue(result['sandboxed'])
        self.assertEqual(result['frames'][0]['letter_count'].tolist(), [2, 0, 3])
        self.assertEqual(result['frames'][0]['joined'].tolist(), ['a-b', '', 'b-cab'])
        self.assertEqual(result['frames'][1]['letter_count'].tolist(), [3, 0])
        self.assertGreater(result['isolation']['rowwise_probe_checks'], 0)

    def test_named_immutable_patterns_and_keyword_accessors(self):
        code = '''def transform(X):
    Y = X.copy()
    first = "a"
    pattern = first + "|b"
    Y["n"] = Y["text"].str.count(pat=pattern, flags=0)
    Y["s"] = Y["text"].str.split().str.join(sep=" ")
    return Y
'''
        self.assertEqual(validate_feature_code(code), (True, 'ok'))

    def test_dataframe_joins_and_series_reductions_stay_forbidden(self):
        for expression in ['X.join(X)', 'X["text"].count()',
                           '"|".join(X["text"])', 'X["text"].str.join',
                           'X["text"].str.count(X["text"].iloc[0])',
                           'X["text"].str.join(X["text"].iloc[0])',
                           'X["text"].str.count("a", flags=X["flag"].iloc[0])']:
            code = f'def transform(X):\n    Y = X.copy()\n    Y["new"] = {expression}\n    return Y\n'
            with self.subTest(expression=expression):
                self.assertFalse(validate_feature_code(code)[0])

    def test_reassigned_shadowed_and_mutable_alias_constants_are_rejected(self):
        bodies = [
            'pattern = "a"\n    pattern = X["text"].iloc[0]\n    Y["n"] = X["text"].str.count(pattern)',
            'pattern = "a"\n    pattern += X["text"].iloc[0]\n    Y["n"] = X["text"].str.count(pattern)',
            'pattern = "a"\n    Y["n"] = X["text"].map(lambda pattern: X["text"].str.count(pattern))',
            'words = ["a"]\n    alias = words\n    alias.append(X["text"].iloc[0])\n    pattern = "|".join(words)\n    Y["n"] = X["text"].str.count(pattern)',
            'pattern = "a"\n    try:\n        1 / 0\n    except Exception as pattern:\n        Y["n"] = X["text"].str.count(pattern)',
            'pattern = "a"\n    match X["text"].iloc[0]:\n        case pattern:\n            Y["n"] = X["text"].str.count(pattern)',
        ]
        for body in bodies:
            with self.subTest(body=body):
                self.assertFalse(validate_feature_code('def transform(X):\n    Y = X.copy()\n    ' + body + '\n    return Y\n')[0])


if __name__ == '__main__':
    unittest.main()
