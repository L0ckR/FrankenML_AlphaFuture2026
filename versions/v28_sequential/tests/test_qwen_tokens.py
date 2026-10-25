"""Offline contracts; fixed counts checked against official tokenizers 0.22.2.

The reference implementation is a development-only oracle. These tests and the
submission run with stdlib alone and never import it or access the network.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frankenml_qwen_tokens import count_text, count_details, metadata, _bpe_count, _ranks
from frankenml_qwen_vocab import ADDED_TOKENS, LICENSE_TEXT, LICENSE_SHA256


class QwenTokenTests(unittest.TestCase):
    def test_official_multilingual_code_and_template_reference_counts(self):
        fixtures = [
            ("", 0), ("hello world", 2), ("Привет, мир!", 6), ("你好世界", 2),
            ("日本語のテストです。", 5), ("السلام عليكم", 3), ("नमस्ते दुनिया", 6),
            ("안녕하세요 세계", 4), ("e\u0301\u0344", 4), ("A\u030a \u212b", 2),
            ("'s 'S 'ſ 't 'T 're 'RE 've 'VE 'm 'M 'll 'LL 'd 'D", 30),
            ("👩\u200d💻 🇺🇳 👍🏽", 18), ("\x00\x01\x1c\x1d\x1e\x1fhi", 7),
            ("x\u00a0x\u1680x\u2003x\u2028x\u2029x\u202fx\u205fx\u3000x", 24),
            ("0123456789 ١٢٣ १२३ ²Ⅻ½", 29),
            ("def fit(X):\n    return X.fillna(0)\n", 14),
            ('{"feature_code": "def transform(X):\\n    return X", "gain": -0.0042}', 25),
            ("<|im_start|>system\nJSON only.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n", 19),
            ("aaa   \r\n\r\n    z", 5),
        ]
        for text, expected in fixtures:
            with self.subTest(text=repr(text)):
                details = count_details(text)
                self.assertTrue(details["exact"])
                self.assertEqual(details["tokens"], expected)
                self.assertIsNone(details["fallback_reason"])

    def test_non_topological_merge_dependencies_are_retained(self):
        # This official pair refers to a piece produced at a later merge rank.
        self.assertEqual(count_text("人力资源"), 1)

    def test_added_tokens_include_non_special_tool_and_thinking_markers(self):
        self.assertEqual(len(ADDED_TOKENS), 33)
        for token in ADDED_TOKENS:
            with self.subTest(token=token):
                self.assertEqual(count_text(token), 1)
                self.assertEqual(count_text(token + token), 2)
        self.assertEqual(count_text("<think></think><tool_call></tool_call>"), 4)

    def test_nfc_matches_composed_text(self):
        for text in ("e\u0301", "A\u030a", "\u0344", "가\u0301"):
            self.assertEqual(count_text(text), count_text(unicodedata.normalize("NFC", text)))

    def test_unknown_unicode_is_explicit_conservative_normalized_bound(self):
        text = "\u0378\u0344"  # Cn plus a character whose NFC UTF-8 grows.
        result = count_details(text)
        self.assertFalse(result["exact"])
        self.assertEqual(result["method"], "nfc_utf8_upper_bound")
        self.assertEqual(result["tokens"], len(unicodedata.normalize("NFC", text).encode()))
        self.assertGreater(result["tokens"], len(text.encode()))
        self.assertEqual(result["fallback_reason"], "unassigned_unicode_in_local_database")

    def test_invalid_unicode_and_nontext_fail_explicitly(self):
        for value in (None, b"hello", 12, ["hello"]):
            with self.assertRaises(TypeError):
                count_text(value)
        for value in ("\ud800", "hello\udfff"):
            with self.assertRaises(ValueError):
                count_text(value)

    def test_actual_64k_numeric_tokens_not_64k_char_estimate(self):
        self.assertEqual(count_text("0" * 65536), 65536)
        self.assertLess(count_text("word " * 16000), 65536)

    def test_heap_merge_matches_simple_ranked_pair_oracle(self):
        ranks = _ranks()
        rng = random.Random(42)
        def naive(raw):
            values = list(raw)
            while True:
                matches = [(ranks[(a, b)][0], i, ranks[(a, b)][1])
                           for i, (a, b) in enumerate(zip(values, values[1:])) if (a, b) in ranks]
                if not matches:
                    return len(values)
                _, i, merged = min(matches)
                values[i:i+2] = [merged]
        for _ in range(100):
            raw = bytes(rng.choice(b" aaabbbccccxyz!?\n") for _ in range(rng.randrange(1, 100)))
            self.assertEqual(_bpe_count(raw), naive(raw))

    def test_asset_provenance_license_and_integrity(self):
        info = metadata()
        self.assertEqual(info["source_sha256"],
                         "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3")
        self.assertEqual(info["merge_count"], 247587)
        self.assertEqual(len(_ranks()), 247587)
        self.assertEqual(hashlib.sha256(LICENSE_TEXT.encode()).hexdigest(), LICENSE_SHA256)
        self.assertIn("Apache License", LICENSE_TEXT)
        self.assertEqual(info["runtime_dependencies"], "python_standard_library_only")

    def test_works_with_site_packages_disabled_and_network_blocked(self):
        code = (
            "import sys,socket,json;sys.path.insert(0,sys.argv[1]);"
            "socket.socket=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network forbidden'));"
            "from frankenml_qwen_tokens import count_details;"
            "print(json.dumps(count_details('Привет, мир!')))"
        )
        result = subprocess.run([sys.executable, "-S", "-c", code, str(ROOT / "src")],
                                capture_output=True, text=True, check=True, timeout=20)
        self.assertEqual(json.loads(result.stdout)["tokens"], 6)


if __name__ == "__main__":
    unittest.main()
