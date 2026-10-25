"""Append-only numerical evidence and compact, task-local experiment memory."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def atomic_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2,
                      default=json_default, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def fingerprint(candidate: dict) -> str:
    keys = ("family", "params", "features", "target_transform",
            "class_weight_power", "feature_code", "feature_request", "ensemble")
    payload = {k: candidate[k] for k in keys if k in candidate
               and not (k == "feature_request" and candidate.get("feature_code"))}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      default=json_default, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Journal:
    def __init__(self, directory: Path, start: float):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "events.jsonl"
        self.start = start
        self.events = []

    def emit(self, event: str, **fields) -> dict:
        row = {"event": event, "elapsed_seconds": round(time.monotonic() - self.start, 3),
               **fields, "wall_time": time.time()}
        self.events.append(row)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False, default=json_default,
                                 allow_nan=False) + "\n")
            out.flush()
        summary = {k: row[k] for k in ("event", "elapsed_seconds", "trial_id", "family", "score", "status") if k in row}
        print(json.dumps(summary, ensure_ascii=False, default=json_default), flush=True)
        return row

