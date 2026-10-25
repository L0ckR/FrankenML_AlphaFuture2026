"""Packaging contract tests; no agent imports, model fits, or network calls."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_submission", ROOT / "scripts/build_submission.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
CANONICAL_SHA256 = "fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35"


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        self.root.mkdir()
        shutil.copytree(ROOT / "src", self.root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "requirements.txt", self.root / "requirements.txt")
        (self.root / "official").mkdir()
        shutil.copy2(ROOT / "official/requirements.txt", self.root / "official/requirements.txt")
        self.output = Path(self.temp.name) / "submission.zip"

    def test_deterministic_flat_archive_matches_current_sources(self):
        first = builder.build_submission(self.root, self.output)
        original_bytes = self.output.read_bytes()
        second = builder.build_submission(self.root, self.output)
        self.assertEqual(first, second)
        self.assertEqual(original_bytes, self.output.read_bytes())
        with zipfile.ZipFile(self.output) as archive:
            self.assertEqual(len(archive.infolist()), len(builder.SOURCE_FILES) + 1)
            self.assertIsNone(archive.testzip())
            self.assertTrue(all("/" not in n and "\\" not in n for n in archive.namelist()))
            self.assertEqual(archive.read("requirements.txt"), (ROOT / "official/requirements.txt").read_bytes())
            for name in builder.SOURCE_FILES:
                self.assertEqual(archive.read(name), (self.root / "src" / name).read_bytes())

    def test_historical_v7_archive_is_preserved(self):
        import hashlib
        archive = ROOT / "submissions/frankenml_solution_v7_flat.zip"
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), CANONICAL_SHA256)

    def test_cli_works_from_an_unrelated_directory(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/build_submission.py"),
                                 "--output", str(self.output)], cwd=self.temp.name,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        import hashlib
        self.assertIn(hashlib.sha256(self.output.read_bytes()).hexdigest(), result.stdout)

    def test_nested_module_rejected(self):
        (self.root / "src/package").mkdir()
        (self.root / "src/package/extra.py").write_text("pass\n")
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.output)

    def test_missing_and_nonflat_imports_rejected(self):
        file = self.root / "src/solution.py"
        original = file.read_bytes()
        snippets = ["from .frankenml_config import Config", "import frankenml.config",
                    "import frankenml_missing", "x = ['python3', '-m', 'frankenml.missing']",
                    "x = ['python3', '-m', 'frankenml_missing']",
                    "program = 'from frankenml_missing import main\\n'",
                    "import importlib; importlib.import_module('frankenml_missing')"]
        for snippet in snippets:
            with self.subTest(snippet=snippet):
                file.write_bytes(original + b"\n" + snippet.encode() + b"\n")
                with self.assertRaises(builder.BuildError):
                    builder.build_submission(self.root, self.output)
        file.write_bytes(original)
        (self.root / "src/frankenml_config.py").unlink()
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.output)

    def test_requirements_must_be_original_even_if_both_copies_changed(self):
        for relative in ["requirements.txt", "official/requirements.txt"]:
            with (self.root / relative).open("ab") as handle:
                handle.write(b"\n# changed\n")
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.output)

    def test_symlink_source_rejected(self):
        file = self.root / "src/solution.py"
        file.unlink()
        file.symlink_to(ROOT / "src/solution.py")
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.output)

    def test_failed_build_preserves_existing_output(self):
        self.output.write_bytes(b"previous-good-artifact")
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.output, max_bytes=100)
        self.assertEqual(self.output.read_bytes(), b"previous-good-artifact")
        self.assertEqual(list(self.output.parent.glob(".submission-*.zip")), [])

    def test_output_cannot_pollute_source(self):
        with self.assertRaises(builder.BuildError):
            builder.build_submission(self.root, self.root / "src/submission.zip")


if __name__ == "__main__":
    unittest.main()
