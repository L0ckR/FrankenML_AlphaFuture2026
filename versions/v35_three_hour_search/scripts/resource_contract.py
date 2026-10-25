"""V35 exact resource comparison for JSON-only physical-fit audits.

Only duration representation differs: JSON 40 and 40.0 are the same positive
finite budget. Seeds/threads/memory remain strict integers. Private readers
retain their source, recipe, split, status, ancestry and score checks.
"""
from __future__ import annotations

import hashlib
import inspect
import math
from pathlib import Path
import builtins
import types

V30_SHA256 = "7102f503cf8ed5ab6b8afb27ad9e7ea8f2975beb2d1c44b28b0daf9d7b1b87aa"


def load_pinned_v30_reader():
    """Load the legacy metadata chain by pinned paths, without package search.

    Detached workers need neither repository PYTHONPATH nor the caller's
    sys.modules cache. All imported local code is checked before execution.
    Fresh historical private readers retain this same narrow import binding.
    """
    root = Path(__file__).resolve().parents[3] / "scripts"
    pins = {
        "audit_v30_tools": V30_SHA256,
        "audit_v29_tools": "b4514abd474b3fe186f0e923e61cd688125365a9055563ae6087e8ab95066549",
        "audit_v27_ensembles": "2b434976eef96b4a5ebed7bf9d57106e0c963853f9bd1abc44902e6c23a8f98f",
        "audit_v27_failure_feedback": "6e4aa114fa24f7fad148663ccd8bb10f590bb1a4c055906c6371e28cc127c7a8",
    }
    cache = {}

    def private_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            # Frozen readers already support their absolute sibling fallback.
            raise ImportError("pinned metadata reader has no package imports")
        return load(name) if name in pins else builtins.__import__(name, globals, locals, fromlist, level)

    def bind_private(module):
        original = module._private
        def private(path, expected, name, *, compact_sites=0, import_overrides=None):
            overrides = {alias: load(alias) for alias in pins if alias != "audit_v30_tools"}
            # Exact compact-reader overrides take precedence over raw readers.
            overrides.update(import_overrides or {})
            value = original(path, expected, name, compact_sites=compact_sites, import_overrides=overrides)
            if Path(path).resolve() == root / "audit_v30_tools.py":
                bind_private(value)
            return value
        module._private = private

    def load(name):
        if name in cache:
            return cache[name]
        path = root / (name + ".py")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != pins[name]:
            raise ValueError("pinned_metadata_import_changed:" + name)
        module = types.ModuleType("_v35_pinned_" + name)
        module.__file__, module.__package__ = str(path), ""
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": private_import}
        exec(compile(raw, str(path), "exec"), module.__dict__)
        cache[name] = module
        if name == "audit_v30_tools":
            bind_private(module)
        return module

    return load("audit_v30_tools")


def physical_resources_match(settings, identity):
    if not isinstance(settings, dict) or not isinstance(identity, dict):
        return False
    for key, minimum in (("seed", 0), ("threads", 1), ("memory_mb", 1)):
        left, right = settings.get(key), identity.get(key)
        if type(left) is not int or type(right) is not int or left < minimum or left != right:
            return False
    left, right = settings.get("time_cap_seconds"), identity.get("time_cap_seconds")
    try:
        return (type(left) in (int, float) and type(right) in (int, float)
                and math.isfinite(left) and math.isfinite(right) and left > 0 and left == right)
    except (OverflowError, ValueError, TypeError):
        return False


def install_pair_reader(base):
    """One exact reviewed predicate replacement in an isolated pinned module.

    No metadata is changed or normalized. No exception is converted to PASS.
    The historical function is retained separately for diagnostic comparison.
    """
    path = Path(base.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != V30_SHA256:
        raise ValueError("physical_pair_reader_source_changed")
    source = inspect.getsource(base._pair)
    before = '''all(exact(fit.get("execution_settings", {}).get(k), identity.get(k))
                    for k in ("seed", "threads", "memory_mb", "time_cap_seconds"))'''
    if source.count(before) != 1:
        raise ValueError("physical_pair_resource_site_changed")
    patched = source.replace(before, '_v35_physical_resources_match(fit.get("execution_settings"), identity)')
    namespace = dict(base.__dict__)
    namespace['_v35_physical_resources_match'] = physical_resources_match
    exec(compile(patched, str(path) + ':v35_finite_duration_contract', 'exec'), namespace)
    base._v35_raw_pair = base._pair
    base._pair = namespace['_pair']
    base._v35_physical_contract = {
        "source_sha256": V30_SHA256,
        "replacement_count": 1,
        "duration_rule": "strict_finite_positive_numeric_equality_no_tolerance",
        "integer_resources": ["seed", "threads", "memory_mb"],
        "metadata_mutated": False,
    }
