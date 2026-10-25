"""Offline Qwen3.8 text token counts using only Python's standard library.

Counts text, not the server's possibly customized chat template. The caller must
count all rendered message/template text and reserve generation separately.
Known Unicode uses the pinned tokenizer's NFC, regex split, bytes and BPE merges.
Unassigned Unicode uses an explicit conservative UTF-8 bound; model weights and
runtime downloads are never needed. Unicode categories follow Python's database;
its version is reported rather than silently assuming the server's version.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import heapq
import re
import struct
import unicodedata
import zlib

from frankenml_qwen_vocab import (ADDED_TOKENS, MERGES_B85, MERGES_SHA256,
                                 MERGE_COUNT, SOURCE_COMMIT, SOURCE_SHA256, SOURCE_URL)

_SPECIAL = re.compile("|".join(re.escape(s) for s in sorted(ADDED_TOKENS, key=len, reverse=True)))
# Unicode White_Space, rather than Python re's extra U+001C..U+001F controls.
_WHITE = r"\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"


def _ranges(points):
    result = []
    start = previous = None
    def escape(n):
        return (r"\u%04x" if n <= 65535 else r"\U%08x") % n
    for point in points:
        if previous is not None and point == previous + 1:
            previous = point
            continue
        if previous is not None:
            result.append(escape(start) + ("-" + escape(previous) if start != previous else ""))
        start = previous = point
    if previous is not None:
        result.append(escape(start) + ("-" + escape(previous) if start != previous else ""))
    return "".join(result)


@lru_cache(maxsize=1)
def _pattern():
    categories = {key: [] for key in "LMN"}
    for codepoint in range(0x110000):
        category = unicodedata.category(chr(codepoint))[0]
        if category in categories:
            categories[category].append(codepoint)
    letter, mark, number = (_ranges(categories[k]) for k in "LMN")
    return re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        + f"|[^\\r\\n{letter}{number}]?[{letter}{mark}]+"
        + f"|[{number}]"
        + f"| ?[^{_WHITE}{letter}{mark}{number}]+[\\r\\n]*"
        + f"|[{_WHITE}]*[\\r\\n]+"
        + f"|[{_WHITE}]+(?![^{_WHITE}])"
        + f"|[{_WHITE}]+")


@lru_cache(maxsize=1)
def _ranks():
    raw = zlib.decompress(base64.b85decode(MERGES_B85))
    if len(raw) != MERGE_COUNT * 12 or hashlib.sha256(raw).hexdigest() != MERGES_SHA256:
        raise ValueError("Qwen merge data integrity check failed")
    return {(left, right): (rank, merged)
            for rank, (left, right, merged) in enumerate(struct.iter_unpack("<III", raw))}


def _bpe_count(raw):
    if len(raw) < 2:
        return len(raw)
    ranks = _ranks()
    values = list(raw)
    following = list(range(1, len(values))) + [-1]
    previous = [-1] + list(range(len(values)-1))
    alive = [True] * len(values)
    heap = []
    def push(left):
        if left < 0 or not alive[left]:
            return
        right = following[left]
        if right < 0:
            return
        pair = ranks.get((values[left], values[right]))
        if pair is not None:
            rank, merged = pair
            heapq.heappush(heap, (rank, left, right, values[left], values[right], merged))
    for left in range(len(values)-1):
        push(left)
    count = len(values)
    while heap:
        _, left, right, a, b, merged = heapq.heappop(heap)
        if not alive[left] or not alive[right] or following[left] != right:
            continue
        if values[left] != a or values[right] != b:
            continue
        values[left] = merged
        alive[right] = False
        following[left] = following[right]
        if following[right] >= 0:
            previous[following[right]] = left
        count -= 1
        push(previous[left])
        push(left)
    return count


@lru_cache(maxsize=4096)
def _cached_piece(raw):
    return _bpe_count(raw)


def _ordinary_count(text):
    if not text:
        return 0
    text = unicodedata.normalize("NFC", text)
    count, end = 0, 0
    for match in _pattern().finditer(text):
        if match.start() != end:
            raise ValueError("Qwen pretokenizer did not cover the complete string")
        raw = match.group().encode("utf-8")
        # Bound cache memory independently of long opaque/code runs.
        count += _cached_piece(raw) if len(raw) <= 256 else _bpe_count(raw)
        end = match.end()
    if end != len(text):
        raise ValueError("Qwen pretokenizer left an unmatched suffix")
    return count


def count_details(text):
    """Return token count and exact/bound provenance for a Unicode string."""
    if not isinstance(text, str):
        raise TypeError("Token counting requires a string")
    categories = {unicodedata.category(c) for c in text}
    if "Cs" in categories:
        raise ValueError("Unpaired surrogate is not valid UTF-8 text")
    if "Cn" in categories:
        tokens = len(unicodedata.normalize("NFC", text).encode("utf-8"))
        return {"tokens": tokens, "exact": False, "method": "nfc_utf8_upper_bound",
                "fallback_reason": "unassigned_unicode_in_local_database"}
    total, end = 0, 0
    for match in _SPECIAL.finditer(text):
        total += _ordinary_count(text[end:match.start()]) + 1
        end = match.end()
    total += _ordinary_count(text[end:])
    return {"tokens": total, "exact": True, "method": "qwen38_offline_bpe",
            "fallback_reason": None}


def count_text(text):
    """Count Qwen tokens; unknown Unicode returns a safe explicitly described bound."""
    return count_details(text)["tokens"]


def metadata():
    return {"method": "qwen38_offline_bpe_with_unknown_unicode_upper_bound",
            "source_url": SOURCE_URL, "source_commit": SOURCE_COMMIT,
            "source_sha256": SOURCE_SHA256, "merges_sha256": MERGES_SHA256,
            "merge_count": MERGE_COUNT, "unicode_version": unicodedata.unidata_version,
            "runtime_dependencies": "python_standard_library_only",
            "scope": "text_tokens_only_chat_template_and_server_hidden_text_excluded",
            "fallback": "NFC UTF-8 upper bound for locally unassigned Unicode",
            "cache_max_entries": 4096, "cache_max_piece_bytes": 256}
