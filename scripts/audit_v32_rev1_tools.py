"""Exact V32 rev1 identity wrapper; all sealed V32 proof checks stay intact."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

try:
    from . import audit_v30_tools as loader
except ImportError:
    import audit_v30_tools as loader

ARCHIVE_SHA256 = "44c9292f68e5b8f23602fcad0cfe5d618ad168b7a82a4427deaea431eb9b76d9"
V32_AUDITOR_SHA256 = "2f1655c3994672a0ba90d2bef6a8e1b203ee40644f21506792ddd727405168b2"
V30_AUDITOR_SHA256 = "7102f503cf8ed5ab6b8afb27ad9e7ea8f2975beb2d1c44b28b0daf9d7b1b87aa"


def _reader(archive_sha256=None):
    value = ARCHIVE_SHA256 if archive_sha256 is None else archive_sha256
    if not re.fullmatch(r"[a-f0-9]{64}", ARCHIVE_SHA256) or value != ARCHIVE_SHA256:
        raise ValueError("audit_requires_exact_built_V32_rev1_archive")
    if hashlib.sha256(Path(loader.__file__).read_bytes()).hexdigest() != V30_AUDITOR_SHA256:
        raise ValueError("frozen_V30_audit_loader_changed")
    module = loader._private(Path(__file__).with_name("audit_v32_tools.py"),
        V32_AUDITOR_SHA256, "_v32_rev1_exact_private_auditor",
        import_overrides={"audit_v30_tools": loader})
    # Archive discriminator only. No recipe, wire, repair, split, training,
    # cache-capacity, ancestry or final-admission check is altered.
    module.V32_ARCHIVE_SHA256 = value
    return module


def compact_payload_module(module_or_path, *, archive_sha256):
    return _reader(archive_sha256).compact_payload_module(module_or_path,
        archive_sha256=archive_sha256)


def audit_ensembles(path, *, archive_sha256, raw_audit=None):
    return _reader(archive_sha256).audit_ensembles(path,
        archive_sha256=archive_sha256, raw_audit=raw_audit)


def audit_run(path, *, archive_sha256=None):
    return _reader(archive_sha256).audit_run(path, archive_sha256=archive_sha256)


def supplement_research_audit(frozen_audit, path, *, archive_sha256):
    return _reader(archive_sha256).supplement_research_audit(frozen_audit, path,
        archive_sha256=archive_sha256)
