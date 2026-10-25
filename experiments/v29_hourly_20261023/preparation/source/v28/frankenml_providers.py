"""The organizer's baseline Chat Completions contract.

The SDK supplies authentication and standard headers. Provider routing headers
require an explicit opt-in for local research. Model defaults, temperature,
reasoning flags and output-token settings are never added. Endpoint and model
always come from the environment.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit


API_FORMATS = {"chat_completions"}
THINKING_MODES = {"default"}


def transport_headers(base_url: str, session_id: str, mode: str = "none") -> dict:
    """Opt-in routing for a configured coding-agent service; no auth changes.

    The organizer's SDK contract remains the default. A Go session identifier
    is conversation routing metadata, never a credential or a model override.
    """
    if mode == "none":
        return {}
    if mode != "opencode_go":
        raise ValueError("Unknown LLM provider header mode")
    url = urlsplit(base_url)
    path = url.path.rstrip("/")
    allowed_path = any(path == prefix or path.startswith(prefix + "/")
                       for prefix in ("/zen/go/v1", "/inference/go"))
    if (url.scheme != "https" or url.hostname != "opencode.ai" or url.username or url.password
            or url.query or url.fragment or not allowed_path):
        raise ValueError("OpenCode Go routing headers require its configured HTTPS endpoint")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise ValueError("Invalid provider session identifier")
    return {"User-Agent": "FrankenML-coding-agent/0.13", "x-opencode-session": session_id}


def endpoint(base_url: str, api_format: str) -> str:
    if api_format not in API_FORMATS:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    base = base_url.rstrip("/")
    suffix = "/chat/completions"
    return base if base.endswith(suffix) else base + suffix


def request_parts(api_format: str, model: str, key: str, session_id: str,
                  system: str, content: str, max_tokens: int,
                  thinking_mode: str = "default") -> tuple[dict, dict]:
    if api_format not in API_FORMATS:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    if thinking_mode not in THINKING_MODES:
        raise ValueError("Unsupported FRANKEN_LLM_THINKING")
    body = {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}]}
    return body, {}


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
    if api_format == "chat_completions":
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
    # Chat prompt_tokens already includes cache reads.
    total_input = input_tokens
    return {"text": visible_text(text), "usage": usage, "input_tokens": input_tokens,
            "output_tokens": output_tokens, "total_input_tokens": total_input,
            "cache_read_tokens": cache_read, "cache_creation_tokens": cache_write,
            "stop_reason": stop_reason,
            "nontext_blocks_omitted": omitted,
            "response_id": result.get("id") if isinstance(result.get("id"), str) else None,
            "response_model": result.get("model") if isinstance(result.get("model"), str) else None}
