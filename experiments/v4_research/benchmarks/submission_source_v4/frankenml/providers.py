"""Small wire-format adapters; endpoints and model names are caller supplied.

No network operation or environment access occurs in this module. Both adapters
use the same explicitly configured service and honest client/session headers.
"""
from __future__ import annotations

import urllib.error
import urllib.request
import re


API_FORMATS = {"chat_completions", "anthropic_messages"}
THINKING_MODES = {"default", "disabled"}


class RejectAuthenticatedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code,
                                     "Authenticated redirects are disabled", headers, None)


def endpoint(base_url: str, api_format: str) -> str:
    if api_format not in API_FORMATS:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    base = base_url.rstrip("/")
    suffix = "/messages" if api_format == "anthropic_messages" else "/chat/completions"
    return base if base.endswith(suffix) else base + suffix


def request_parts(api_format: str, model: str, key: str, session_id: str,
                  system: str, content: str, max_tokens: int,
                  thinking_mode: str = "default") -> tuple[dict, dict]:
    if api_format not in API_FORMATS:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    if thinking_mode not in THINKING_MODES:
        raise ValueError("Unsupported FRANKEN_LLM_THINKING")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key,
               "User-Agent": "FrankenML/0.2", "x-opencode-session": session_id}
    body = {"model": model, "max_tokens": int(max_tokens), "temperature": 0.25}
    if api_format == "anthropic_messages":
        headers["anthropic-version"] = "2023-06-01"
        body.update(system=system, messages=[{"role": "user", "content": content}])
        if thinking_mode == "disabled":
            body["thinking"] = {"type": "disabled"}
    else:
        body["messages"] = [{"role": "system", "content": system},
                            {"role": "user", "content": content}]
    return body, headers


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def visible_text(text: str) -> str:
    """Remove explicitly marked reasoning, including an unfinished final block.

    Structured thinking/reasoning fields never enter this function: only public
    text content is selected below. Raw provider envelopes are never logged.
    """
    text = re.sub(r"<(think|thinking|reasoning|analysis)>.*?</\1>", "", text,
                  flags=re.S | re.I)
    return re.sub(r"<(?:think|thinking|reasoning|analysis)>.*$", "", text,
                  flags=re.S | re.I).strip()


def response_parts(result: dict, api_format: str) -> dict:
    if not isinstance(result, dict):
        raise ValueError("Provider response must be a JSON object")
    usage = result.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    if api_format == "anthropic_messages":
        blocks = result.get("content", [])
        if not isinstance(blocks, list):
            blocks = []
        text = "\n".join(block["text"] for block in blocks
                         if isinstance(block, dict) and block.get("type") == "text"
                         and isinstance(block.get("text"), str))
        input_tokens, output_tokens = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        cache_read = _count(usage.get("cache_read_input_tokens"))
        cache_write = _count(usage.get("cache_creation_input_tokens"))
        stop_reason = result.get("stop_reason")
        omitted = sum(isinstance(block, dict) and block.get("type") != "text" for block in blocks)
    elif api_format == "chat_completions":
        choices = result.get("choices", [])
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("message", {})
        text = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(text, list):
            text = "\n".join(block["text"] for block in text
                             if isinstance(block, dict) and block.get("type") in {None, "text", "output_text"}
                             and isinstance(block.get("text"), str))
        input_tokens = _count(usage.get("prompt_tokens", usage.get("input_tokens")))
        output_tokens = _count(usage.get("completion_tokens", usage.get("output_tokens")))
        details = usage.get("prompt_tokens_details") or {}
        cache_read = _count(details.get("cached_tokens")) if isinstance(details, dict) else None
        cache_write = None
        stop_reason = choice.get("finish_reason")
        omitted = int(isinstance(message, dict) and any(message.get(key) for key in
                      ("reasoning", "reasoning_content", "thinking")))
    else:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    if not isinstance(text, str):
        text = ""
    # Chat prompt_tokens already includes cache reads. Anthropic input_tokens is
    # the uncached category; keep cache counts separate instead of double-counting.
    total_input = input_tokens
    if api_format == "anthropic_messages" and total_input is not None:
        total_input += (cache_read or 0) + (cache_write or 0)
    return {"text": visible_text(text), "usage": usage, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "total_input_tokens": total_input,
            "cache_read_tokens": cache_read, "cache_creation_tokens": cache_write,
            "stop_reason": stop_reason,
            "nontext_blocks_omitted": omitted,
            "response_id": result.get("id") if isinstance(result.get("id"), str) else None,
            "response_model": result.get("model") if isinstance(result.get("model"), str) else None}
