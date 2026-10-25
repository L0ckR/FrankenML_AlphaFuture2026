"""One live, data-free probe of the exact V30 rev1 MiMo wire contract.

Run only after the predecessor process/receipt barrier. No retry, fallback,
benchmark rows, installations, full provider envelopes or credential logging.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import types
import zipfile

CANDIDATE_SHA = "d26357c67e1a90a4ec03757f56146088b4162c901fd7d6d3546e5975c2349542"
PROVIDER_SOURCE_SHA = "2c28536e2e3dc0caf6844269236ee90884237c37bbaefef475b4b9b0f315d994"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_provider(candidate):
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError("Expected the exact approved V30 rev1 archive")
    with zipfile.ZipFile(candidate) as archive:
        raw = archive.read("frankenml_providers.py")
    if hashlib.sha256(raw).hexdigest() != PROVIDER_SOURCE_SHA:
        raise ValueError("Exact provider source mismatch")
    module = types.ModuleType("_v30_probe_exact_provider")
    exec(compile(raw, "approved_zip/frankenml_providers.py", "exec"), module.__dict__)
    return module


def payload(provider, env):
    parameter = provider.completion_limit_parameter(env["OPENAI_BASE_URL"], env["OPENAI_MODEL"])
    if parameter != "max_completion_tokens":
        raise ValueError("Expected the exact capped MiMo route")
    body, _ = provider.request_parts("chat_completions", env["OPENAI_MODEL"], "", "v30-hourly-preflight",
        "Reply with exactly the requested JSON object. No explanation.",
        'Reply with {"ready":true}.', 8192, "default", output_limit_parameter=parameter)
    return body


def error_metadata(exc):
    out = {"error_type": type(exc).__name__}
    status = getattr(exc, "status_code", None)
    if type(status) is int:
        out["http_status"] = status
    body = getattr(exc, "body", {})
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            code = error.get("code")
            if isinstance(code, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", code):
                out["provider_error_code"] = code
    return out


async def request_once(client_type, env, body, headers, timeout_seconds=120.):
    async def operation():
        async with client_type(api_key=env["OPENAI_API_KEY"], base_url=env["OPENAI_BASE_URL"],
                timeout=timeout_seconds, max_retries=0, default_headers=headers) as client:
            return await client.chat.completions.create(**body)
    # Bound the whole operation, in addition to individual SDK transport phases.
    # The queue supplies a separate process watchdog for cancellation overruns.
    return await asyncio.wait_for(operation(), timeout=timeout_seconds)


def probe(candidate, credentials_path, output):
    if output.exists():
        raise FileExistsError("Probe receipt already exists; no automatic retry")
    provider = exact_provider(candidate)
    env = json.loads(credentials_path.read_text())
    body = payload(provider, env)
    started = time.monotonic()
    receipt = {"passed": False, "candidate_sha256": CANDIDATE_SHA,
        "probe_source_sha256": sha(__file__), "provider_source_sha256": PROVIDER_SOURCE_SHA,
        "model": env["OPENAI_MODEL"], "api_format": "chat_completions",
        "provider_headers": env["FRANKEN_LLM_PROVIDER_HEADERS"],
        "base_url_sha256": hashlib.sha256(env["OPENAI_BASE_URL"].rstrip("/").encode()).hexdigest(),
        "credential_envmap_sha256": sha(credentials_path),
        "benchmark_rows_sent": False, "credentials_saved": False, "attempts": 1,
        "wire_limit_parameter": "max_completion_tokens", "wire_limit": 8192,
        "timeout_seconds": 120., "sdk_max_retries": 0}
    try:
        from openai import AsyncOpenAI
        headers = provider.transport_headers(env["OPENAI_BASE_URL"], "v30-hourly-preflight",
                                             env["FRANKEN_LLM_PROVIDER_HEADERS"])
        result = asyncio.run(request_once(AsyncOpenAI, env, body, headers))
        parts = provider.response_parts(result.model_dump(), "chat_completions")
        decoded = json.loads(parts["text"])
        receipt.update(response_id=parts["response_id"], response_model=parts["response_model"],
            input_tokens=parts["input_tokens"], output_tokens=parts["output_tokens"],
            stop_reason=parts["stop_reason"], passed=isinstance(decoded, dict)
                and set(decoded)=={"ready"} and decoded["ready"] is True)
    except Exception as exc:
        receipt.update(error_metadata(exc))
    receipt.update(wall_seconds=round(time.monotonic()-started, 3),
                   completed_utc=datetime.now(timezone.utc).isoformat())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(receipt, stream, indent=2); stream.write("\n")
    print(json.dumps(receipt))
    return 0 if receipt["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--credentials-env-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return probe(args.candidate, args.credentials_env_file, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
