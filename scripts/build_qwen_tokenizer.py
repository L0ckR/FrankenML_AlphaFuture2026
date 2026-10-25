#!/usr/bin/env python3
"""Reproduce the flat, stdlib-only Qwen tokenizer asset from pinned local inputs.

This developer utility never downloads anything and does not load model weights.
The compressed representation changes token IDs, preserving merge order/pairs;
it is suitable for token counts, not for generating inference input IDs.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib

SOURCE_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
COMMIT = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
LICENSE_SHA256 = "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"


def byte_decoder():
    initial = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    values, chars = initial[:], initial[:]
    for value in range(256):
        if value not in initial:
            values.append(value)
            chars.append(256 + len(chars) - len(initial))
    return dict(zip(map(chr, chars), values))


def build(source, license_path, output):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Tokenizer differs from the reviewed official revision")
    data = json.loads(raw)
    if data["normalizer"] != {"type": "NFC"}:
        raise ValueError("Unsupported normalizer")
    model = data["model"]
    if (model["type"] != "BPE" or model["dropout"] is not None
            or model["ignore_merges"] or model["byte_fallback"]):
        raise ValueError("Unsupported BPE contract")
    decoder = byte_decoder()
    ids = {bytes([i]): i for i in range(256)}
    # Qwen's merge list is not topologically ordered: some pairs refer to
    # pieces produced by later merges. Assign all vocabulary identities first.
    for token in model["vocab"]:
        raw_token = bytes(decoder[c] for c in token)
        if raw_token not in ids:
            ids[raw_token] = len(ids)
    triples = bytearray()
    seen = set()
    for pair in model["merges"]:
        left, right = pair.split(" ")
        a = bytes(decoder[c] for c in left)
        b = bytes(decoder[c] for c in right)
        if a not in ids or b not in ids or a+b not in ids or (a, b) in seen:
            raise ValueError("Unexpected merge vocabulary or duplicate pair")
        seen.add((a, b))
        merged = a + b
        triples.extend(struct.pack("<III", ids[a], ids[b], ids[merged]))
    added = []
    for token in data["added_tokens"]:
        if any(token.get(k) for k in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError("Unsupported added-token extraction")
        added.append(token["content"])
    license_raw = Path(license_path).read_bytes()
    # The complete official license is distributed inside the Python asset.
    if hashlib.sha256(license_raw).hexdigest() != LICENSE_SHA256:
        raise ValueError("License differs from the pinned official revision")
    encoded = base64.b85encode(zlib.compress(bytes(triples), 9)).decode("ascii")
    lines = [
        '"""Generated Qwen3.8-27B tokenizer-count data; do not edit by hand.\n\n',
        'Derived from the Qwen repository under Apache-2.0. Modified representation:\n',
        'only ordered BPE pairs and added tokens, with private count-only token IDs.\n',
        'No weights, network operations, or third-party tokenizer implementation.\n',
        'Rebuild with scripts/build_qwen_tokenizer.py from the pinned official inputs.\n',
        '"""\n',
        f'SOURCE_URL = "https://huggingface.co/Qwen/Qwen3.8-27B/blob/{COMMIT}/tokenizer.json"\n',
        f'SOURCE_COMMIT = {COMMIT!r}\nSOURCE_SHA256 = {SOURCE_SHA256!r}\n',
        f'MERGES_SHA256 = {hashlib.sha256(triples).hexdigest()!r}\n',
        f'MERGE_COUNT = {len(model["merges"])}\n',
        f'ADDED_TOKENS = {tuple(added)!r}\n',
        f'LICENSE_SHA256 = {hashlib.sha256(license_raw).hexdigest()!r}\n',
        f'LICENSE_TEXT = {license_raw.decode("utf-8")!r}\n',
        'MERGES_B85 = (\n',
    ]
    lines.extend(f'    b"{encoded[i:i+100]}"\n' for i in range(0, len(encoded), 100))
    lines.append(')\n')
    result = "".join(lines).encode("utf-8")
    Path(output).write_bytes(result)
    return {"source_sha256": SOURCE_SHA256, "output_sha256": hashlib.sha256(result).hexdigest(),
            "source_bytes": len(raw), "output_bytes": len(result), "merge_count": len(model["merges"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.license, args.output), sort_keys=True))
