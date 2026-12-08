"""Chat Completions transport with narrow, explicit provider capabilities.

The SDK supplies authentication and standard headers. Provider routing headers
require an explicit opt-in for local research. V41 selects JSON object mode
with thinking disabled for the exact documented MiMo Flash routes following
paired live contract checks. This is a fixed policy, never a retry change or
a fabricated reasoning-effort level. Explicit baseline/json_mode remain available.
Unknown providers retain the baseline contract. Endpoint and model always come
from the environment. No model/endpoint fallback is applied.

The exact OpenRouter Qwen3.8-27B route additionally supports an explicitly
enabled reasoning effort. Auto provisionally selects medium; this is a policy
choice awaiting measured comparison, not a claim that it is optimal. JSON
object mode constrains syntax only; the local proposal validator still applies.
"""
from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urlsplit


API_FORMATS = {"chat_completions"}
THINKING_MODES = {"default"}
QWEN_REASONING_POLICIES = {"qwen_low": "low", "qwen_medium": "medium", "qwen_xhigh": "xhigh"}
WIRE_POLICIES = {"auto", "baseline", "json_mode", "fast_json", *QWEN_REASONING_POLICIES}


def canonical_wire_sha256(wire_body: dict) -> str:
    """Digest effective native fields independently of SDK JSON key ordering."""
    return hashlib.sha256(json.dumps(wire_body, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def mimo_flash_wire_capability(base_url: str, model: str) -> bool:
    """Narrow identity check, not a guess based on a model-name substring.

    Xiaomi documents JSON object mode and thinking enabled/disabled. Go's
    current Chat endpoint and its legacy documented route proxy that model.
    Other gateways, models, paths, ports and URL credentials are not inferred.
    """
    if model != "mimo-v2.6-flash":
        return False
    try:
        url = urlsplit(base_url)
        if (url.scheme != "https" or url.username or url.password or url.query
                or url.fragment or url.port not in {None, 443}):
            return False
    except ValueError:
        return False
    routes = {"api.xiaomimimo.com": {"/v1"},
              "opencode.ai": {"/inference/go/openai/v1", "/zen/go/v1"}}
    return url.path.rstrip("/") in routes.get(url.hostname, set())


def openrouter_qwen_wire_capability(base_url: str, model: str) -> bool:
    """Allow this documented route only; never infer support on other gateways."""
    if model != "qwen/qwen3.8-27b" or not isinstance(base_url, str):
        return False
    # Reject even empty query/fragment/user-info delimiters and ambiguous URL
    # forms. These fields must never make their way into SDK routing or logs.
    if "?" in base_url or "#" in base_url or any(c.isspace() or ord(c) < 32 for c in base_url):
        return False
    try:
        url = urlsplit(base_url)
        return (url.scheme == "https" and url.hostname == "openrouter.ai"
            and url.netloc in {"openrouter.ai", "openrouter.ai:443"}
            and url.username is None and url.password is None
            and url.port in {None, 443} and url.path in {"/api/v1", "/api/v1/"}
            and not url.query and not url.fragment)
    except ValueError:
        return False


def resolve_wire_policy(base_url: str, model: str, policy: str = "auto") -> str:
    if policy not in WIRE_POLICIES:
        raise ValueError("Unsupported FRANKEN_LLM_WIRE_POLICY")
    capable = mimo_flash_wire_capability(base_url, model)
    qwen_capable = openrouter_qwen_wire_capability(base_url, model)
    selected = (("fast_json" if capable else "qwen_medium" if qwen_capable else "baseline")
        if policy == "auto" else policy)
    if selected in QWEN_REASONING_POLICIES and not qwen_capable:
        raise ValueError("Qwen reasoning policy requires the exact supported OpenRouter endpoint and model")
    if selected in {"json_mode", "fast_json"} and not capable:
        raise ValueError("Structured wire policy requires a documented MiMo Flash endpoint")
    return selected


def wire_policy_metadata(policy: str) -> dict:
    """Safe policy facts; absent overrides leave provider defaults unknown."""
    if policy not in WIRE_POLICIES - {"auto"}:
        raise ValueError("Expected a resolved wire policy")
    effort = QWEN_REASONING_POLICIES.get(policy)
    return {"reasoning_override_applied": effort is not None,
        "reasoning_enabled": True if effort is not None else None,
        "reasoning_effort": effort,
        "reasoning_excluded_from_response": True if effort is not None else None,
        "provider_require_parameters": True if effort is not None else None,
        "completion_token_budget_scope": "reasoning_and_answer" if effort is not None else None,
        "reasoning_policy_validation": "provisional_unbenchmarked" if effort is not None else None}


def sdk_request_arguments(wire_body: dict) -> dict:
    """Translate the already-hashed native body at the SDK boundary only.

    OpenAI's SDK does not accept thinking/reasoning/provider keywords.
    extra_body merges these validated fields into the actual top-level JSON;
    it is not part of our native wire body or its digest.
    """
    if not isinstance(wire_body, dict) or "extra_body" in wire_body:
        raise ValueError("Expected a flat provider request body")
    arguments = dict(wire_body)
    extensions = {}
    if "thinking" in arguments and ("reasoning" in arguments or "provider" in arguments):
        raise ValueError("Conflicting provider reasoning extensions")
    if "thinking" in arguments:
        thinking = arguments.pop("thinking")
        if (not isinstance(thinking, dict) or set(thinking) != {"type"}
                or thinking["type"] not in {"enabled", "disabled"}):
            raise ValueError("Unsupported provider thinking payload")
        extensions["thinking"] = dict(thinking)
    if "reasoning" in arguments or "provider" in arguments:
        reasoning, provider = arguments.pop("reasoning", None), arguments.pop("provider", None)
        if (not isinstance(reasoning, dict) or set(reasoning) != {"effort", "enabled", "exclude"}
                or not isinstance(reasoning["effort"], str)
                or reasoning["effort"] not in {"low", "medium", "xhigh"}
                or reasoning["enabled"] is not True or reasoning["exclude"] is not True):
            raise ValueError("Unsupported OpenRouter reasoning payload")
        if (not isinstance(provider, dict) or set(provider) != {"require_parameters"}
                or provider["require_parameters"] is not True):
            raise ValueError("OpenRouter must require supported request parameters")
        if (arguments.get("model") != "qwen/qwen3.8-27b"
                or arguments.get("response_format") != {"type": "json_object"}
                or "max_completion_tokens" in arguments
                or isinstance(arguments.get("max_tokens"), bool)
                or not isinstance(arguments.get("max_tokens"), int)
                or not 128 <= arguments["max_tokens"] <= 8192):
            raise ValueError("Unsupported OpenRouter completion contract")
        extensions.update(reasoning=dict(reasoning), provider=dict(provider))
    if extensions:
        arguments["extra_body"] = extensions
    return arguments


def completion_limit_parameter(base_url: str, model: str) -> str | None:
    """Only known routes get a wire cap; never guess on arbitrary proxies.

    Xiaomi documents max_completion_tokens including reasoning:
    https://mimo.mi.com/docs/api/text-generation/openai-api
    OpenCode Go advertises the OpenAI-compatible Chat Completions interface:
    https://opencode.ai/docs/go/
    Its exact MiMo route is a passthrough without a max-token-field override:
    https://github.com/anomalyco/models.dev/blob/dev/providers/opencode-go/models/mimo-v2.6-flash.toml
    Current OpenCode Chat lowering defaults to max_completion_tokens:
    https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/protocols/openai-chat.ts
    This is a capability decision, not a claim of live gateway verification.
    """
    if openrouter_qwen_wire_capability(base_url, model):
        return "max_tokens"
    url = urlsplit(base_url)
    if not model.lower().startswith("mimo-") or url.scheme != "https":
        return None
    if url.hostname == "api.xiaomimimo.com" and url.path.rstrip("/") == "/v1":
        return "max_completion_tokens"
    if url.hostname == "opencode.ai" and url.path.rstrip("/") in {
            "/zen/go/v1", "/inference/go", "/inference/go/openai/v1"}:
        return "max_completion_tokens"
    return None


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
                  thinking_mode: str = "default", *, output_limit_parameter: str | None = None,
                  base_url: str = "", wire_policy: str = "auto") -> tuple[dict, dict]:
    if api_format not in API_FORMATS:
        raise ValueError("Unsupported FRANKEN_LLM_API_FORMAT")
    if thinking_mode not in THINKING_MODES:
        raise ValueError("Unsupported FRANKEN_LLM_THINKING")
    body = {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}]}
    selected = resolve_wire_policy(base_url, model, wire_policy)
    if selected in {"json_mode", "fast_json", *QWEN_REASONING_POLICIES}:
        body["response_format"] = {"type": "json_object"}
    if selected == "fast_json":
        body["thinking"] = {"type": "disabled"}
    if selected in QWEN_REASONING_POLICIES:
        if (output_limit_parameter != "max_tokens" or isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int) or not 128 <= max_tokens <= 8192):
            raise ValueError("Qwen requires a shared max_tokens budget of at most 8192")
        body["reasoning"] = {"effort": QWEN_REASONING_POLICIES[selected], "enabled": True, "exclude": True}
        body["provider"] = {"require_parameters": True}
    if output_limit_parameter is not None:
        if output_limit_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unsupported completion limit parameter")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 128:
            raise ValueError("Invalid completion token limit")
        body[output_limit_parameter] = max_tokens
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
        output_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = _count(output_details.get("reasoning_tokens")) if isinstance(output_details, dict) else None
        details = usage.get("prompt_tokens_details") or {}
        cache_read = _count(details.get("cached_tokens")) if isinstance(details, dict) else None
        cache_write = None
        stop_reason = choice.get("finish_reason")
        omitted = int(isinstance(message, dict) and any(message.get(key) for key in
                      ("reasoning", "reasoning_content", "reasoning_details", "thinking")))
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
            "reasoning_tokens": reasoning_tokens,
            "nontext_blocks_omitted": omitted,
            "response_id": result.get("id") if isinstance(result.get("id"), str) else None,
            "response_model": result.get("model") if isinstance(result.get("model"), str) else None}
