"""Repackage the verified v6 into the organizer's root-only Python contract.

Run from any directory. Only module names, source-root paths and source-file
read permissions change. No model/search/LLM settings are changed here.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "v6_investigation" / "deliverables" / "frankenml_solution_v6.zip"
OFFICIAL_REQUIREMENTS = ROOT.parent / "upload" / "requirements.txt"
EXPECTED_V6 = "021a745c91e611219576d52f7a7f3b82bafd6f14ee26ed27138eed0ebecb9d05"
EXPECTED_REQUIREMENTS = "9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    assert sha(PREVIOUS.read_bytes()) == EXPECTED_V6
    source = ROOT / "source"
    output = ROOT / "deliverables"
    source.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    changes = []
    mapping = {}
    import_count = 0
    contents = {}
    with zipfile.ZipFile(PREVIOUS) as old:
        assert old.testzip() is None
        assert old.read("frankenml/__init__.py").strip() == b""
        modules = {Path(name).stem for name in old.namelist()
                   if name.startswith("frankenml/") and name.endswith(".py")
                   and name != "frankenml/__init__.py"}
        for name in sorted(old.namelist()):
            if name == "requirements.txt":
                original = old.read(name)
                assert original == OFFICIAL_REQUIREMENTS.read_bytes()
                assert sha(original) == EXPECTED_REQUIREMENTS
                contents[name] = original
                mapping[name] = name
                continue
            if not name.endswith(".py") or name == "frankenml/__init__.py":
                continue
            target = "solution.py" if name == "solution.py" else "frankenml_" + Path(name).name
            original = old.read(name).decode("utf-8")
            text = original
            tree = ast.parse(original)
            relative = [node for node in ast.walk(tree)
                        if isinstance(node, ast.ImportFrom) and node.level]
            for node in relative:
                assert node.level == 1 and node.module in modules
            text, count = re.subn(r"(?m)^(\s*)from \.([a-z_]+) import ",
                                 r"\1from frankenml_\2 import ", text)
            assert count == len(relative), (name, count, len(relative))
            import_count += count
            # Includes the generated trial_program string and subprocess -m
            # module names, as well as the entrypoint's absolute imports.
            for module in sorted(modules, key=len, reverse=True):
                text = text.replace("frankenml." + module, "frankenml_" + module)
            if name == "frankenml/engine.py":
                old_path = "self.package_root = Path(__file__).resolve().parent.parent"
                assert text.count(old_path) == 1
                text = text.replace(old_path, "self.package_root = Path(__file__).resolve().parent")
            if name == "frankenml/sandbox.py":
                old_path = "package_root = Path(__file__).resolve().parents[1]"
                assert text.count(old_path) == 1
                text = text.replace(old_path, "package_root = Path(__file__).resolve().parent")
                old_permission = '    add(package_root / "frankenml", read_rights)'
                assert text.count(old_permission) == 1
                new_permission = '''    # Source files share the task directory in the platform's flat layout.
    # Allow module discovery and reading only these Python sources, without
    # granting read access to the neighboring task data or run artifacts.
    add(package_root, (1 << 3))  # READ_DIR only, not READ_FILE
    for module_path in package_root.glob("frankenml_*.py"):
        if module_path.is_file() and not module_path.is_symlink():
            add(module_path, (1 << 2))  # READ_FILE for trusted source modules'''
                text = text.replace(old_permission, new_permission)
            ast.parse(text, filename=target)
            assert "frankenml." not in text, name
            assert not any(isinstance(node, ast.ImportFrom) and node.level
                           for node in ast.walk(ast.parse(text))), name
            contents[target] = text.encode("utf-8")
            mapping[name] = target
            if text != original:
                changes.extend(difflib.unified_diff(original.splitlines(keepends=True),
                    text.splitlines(keepends=True), fromfile="v6/" + name, tofile="v7/" + target))
    assert import_count == 29
    assert len(contents) == 20
    for name, data in contents.items():
        assert "/" not in name and "\\" not in name
        assert name.endswith(".py") or name == "requirements.txt"
        (source / name).write_bytes(data)
    assert {p.name for p in source.iterdir() if p.is_file()} == set(contents)
    archive = output / "frankenml_solution_v7_flat.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(contents):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 20, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, contents[name], compresslevel=9)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(contents)
        assert not any(i.is_dir() for i in z.infolist())
        assert all(z.read(name) == data for name, data in contents.items())
    manifest = {
        "source_v6_sha256": EXPECTED_V6,
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha(archive.read_bytes()),
        "python_files": sum(name.endswith(".py") for name in contents),
        "requirements_identical": True,
        "relative_imports_rewritten": import_count,
        "files": {name: sha(data) for name, data in sorted(contents.items())},
        "source_mapping": mapping,
        "omitted_v6_files": ["RUN.txt", "frankenml/__init__.py"],
        "changes": ["flat Python module names and imports", "child-process module names",
                    "source root paths", "Landlock source module read permissions"],
    }
    (ROOT / "source_frozen_v7.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "v6_to_v7.patch").write_text("".join(changes), encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items()
                      if key not in {"files", "source_mapping"}}, indent=2))


if __name__ == "__main__":
    main()
