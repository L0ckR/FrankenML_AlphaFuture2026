"""Independent review of the frozen flat archive; no production edits/API calls."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source"
ARCHIVE = ROOT / "deliverables/frankenml_solution_v7_flat.zip"
PREVIOUS = ROOT.parent / "v6_investigation/deliverables/frankenml_solution_v6.zip"
OFFICIAL = ROOT.parent / "upload/requirements.txt"
REVIEW = ROOT / "review"
EXPECTED = "fcd4f214025559640117dbdf200c1ee5fd11aca23e7ab1358e810931d2193a35"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(node):
    return ast.dump(node, include_attributes=False)


OLD_PERMISSION = ast.parse('add(package_root / "frankenml", read_rights)').body
NEW_PERMISSION = ast.parse('''add(package_root, (1 << 3))
for module_path in package_root.glob("frankenml_*.py"):
    if module_path.is_file() and not module_path.is_symlink():
        add(module_path, (1 << 2))
''').body


class NormalizeRelocation(ast.NodeTransformer):
    def __init__(self, filename, old):
        self.filename = filename
        self.old = old
        self.path_changes = 0
        self.permission_changes = 0

    def visit_ImportFrom(self, node):
        if node.level:
            assert self.old and node.level == 1 and node.module
            node.module = "frankenml_" + node.module
            node.level = 0
        elif (node.module or "").startswith("frankenml."):
            assert self.old
            node.module = node.module.replace("frankenml.", "frankenml_", 1)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = node.value.replace("frankenml.", "frankenml_")
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if self.filename == "frankenml_engine.py":
            target = ast.parse("self.package_root = None").body[0].targets[0]
        elif self.filename == "frankenml_sandbox.py":
            target = ast.Name(id="package_root", ctx=ast.Store())
        else:
            return node
        if len(node.targets) == 1 and dump(node.targets[0]) == dump(target):
            expr = "Path(__file__).resolve().parent"
            if self.old:
                expr += ".parent" if self.filename == "frankenml_engine.py" else "s[1]"
            expected = ast.parse(expr, mode="eval").body
            assert dump(node.value) == dump(expected), (self.filename, dump(node.value))
            node.value = ast.Constant(value="<source-directory>")
            self.path_changes += 1
        return node

    def visit_FunctionDef(self, node):
        if self.filename == "frankenml_sandbox.py" and node.name == "_install_landlock":
            wanted = OLD_PERMISSION if self.old else NEW_PERMISSION
            spans = [i for i in range(len(node.body) - len(wanted) + 1)
                     if [dump(x) for x in node.body[i:i+len(wanted)]] == [dump(x) for x in wanted]]
            assert len(spans) == 1, spans
            i = spans[0]
            node.body[i:i+len(wanted)] = [ast.Expr(value=ast.Constant(value="<source-read-permissions>"))]
            self.permission_changes += 1
        return self.generic_visit(node)


def main():
    started = time.monotonic()
    manifest = json.loads((ROOT / "source_frozen_v7.json").read_text())
    result = {"external_api_calls": 0, "production_modified": False, "checks": {}}
    checks = result["checks"]
    checks["archive_sha256"] = digest(ARCHIVE.read_bytes()) == EXPECTED
    before = {name: digest((SOURCE / name).read_bytes()) for name in manifest["files"]}
    checks["source_matches_frozen_manifest"] = before == manifest["files"]
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        checks["zip_crc"] = z.testzip() is None
        checks["exactly_twenty_unique_root_files"] = (len(names) == len(set(names)) == 20 and all(
            "/" not in n and "\\" not in n and not x.is_dir() for n, x in zip(names, z.infolist())))
        checks["only_python_and_requirements"] = all(n.endswith(".py") or n == "requirements.txt" for n in names)
        checks["nineteen_python_modules"] = sum(n.endswith(".py") for n in names) == 19
        checks["no_symlink_members"] = all((x.external_attr >> 16) & 0o170000 != 0o120000 for x in z.infolist())
        checks["requirements_exact_original"] = z.read("requirements.txt") == OFFICIAL.read_bytes()
        checks["zip_matches_frozen_sources"] = (set(names) == set(manifest["files"]) and all(
            digest(z.read(n)) == manifest["files"][n] for n in names))
        python = {Path(n).stem: z.read(n).decode() for n in names if n.endswith(".py")}
        trees = {name: ast.parse(text, filename=name + ".py") for name, text in python.items()}
        local_imports = []
        bad_imports = []
        for name, tree in trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.level or (node.module or "").startswith("frankenml."):
                        bad_imports.append([name, node.lineno, node.module, node.level])
                    if (node.module or "").startswith("frankenml_"):
                        local_imports.append([name, node.lineno, node.module])
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "frankenml" or alias.name.startswith("frankenml."):
                            bad_imports.append([name, node.lineno, alias.name])
                        elif alias.name.startswith("frankenml_"):
                            local_imports.append([name, node.lineno, alias.name])
        checks["no_relative_or_legacy_package_imports"] = not bad_imports
        checks["all_local_import_targets_present"] = all(n in python for _, _, n in local_imports)
        checks["no_legacy_package_literals"] = all("frankenml." not in text for text in python.values())
        result["local_import_statements"] = len(local_imports)
        checks["all_python_parses"] = len(trees) == 19
        matches = {}
        with zipfile.ZipFile(PREVIOUS) as old:
            checks["old_init_empty"] = old.read("frankenml/__init__.py").strip() == b""
            for name, tree in trees.items():
                previous_name = "solution.py" if name == "solution" else "frankenml/" + name.removeprefix("frankenml_") + ".py"
                original = ast.parse(old.read(previous_name).decode())
                left = NormalizeRelocation(name + ".py", True)
                right = NormalizeRelocation(name + ".py", False)
                matches[name] = dump(left.visit(original)) == dump(right.visit(copy.deepcopy(tree)))
                assert left.path_changes == right.path_changes
                assert left.permission_changes == right.permission_changes
        checks["only_declared_relocation_changes_in_all_module_asts"] = all(matches.values())
        result["normalized_ast_equivalent_modules"] = matches
        task = REVIEW / "landlock_task"
        work = task / "runs/review"
        work.mkdir(parents=True, exist_ok=True)
        for name in names:
            (task / name).write_bytes(z.read(name))
        (task / "marker.txt").write_text("neighbor data must not be readable\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "FRANKEN_"))}
    env.update({"PYTHONPATH": str(task), "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    child = subprocess.run([sys.executable, "-B", str(REVIEW / "landlock_child.py"), str(task), str(work)],
                           cwd=work, env=env, capture_output=True, text=True, timeout=45)
    (REVIEW / "landlock_stdout.txt").write_text(child.stdout)
    (REVIEW / "landlock_stderr.txt").write_text(child.stderr)
    result["landlock_child_exit_code"] = child.returncode
    result["landlock"] = json.loads(child.stdout)
    result["archive_sha256"] = digest(ARCHIVE.read_bytes())
    checks["frozen_sources_unchanged_after_review"] = before == {
        name: digest((SOURCE / name).read_bytes()) for name in manifest["files"]}
    checks["copied_sources_unchanged_after_landlock"] = before == {
        name: digest((task / name).read_bytes()) for name in manifest["files"]}
    result["static_checks_passed"] = sum(bool(v) for v in checks.values())
    result["static_checks_total"] = len(checks)
    result["wall_seconds"] = time.monotonic() - started
    result["static_pass"] = all(checks.values())
    (REVIEW / "independent_review_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    assert result["static_pass"], result
    assert child.returncode == 0, child.stderr
    assert result["landlock"]["status"] in {"passed", "unavailable"}


if __name__ == "__main__":
    main()
