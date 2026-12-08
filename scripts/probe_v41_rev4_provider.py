"""One data-free live probe of the exact V41 native JSON-object wire policy.

Explicit disabled thinking; no retry, baseline downgrade, data rows, credential output,
header output, environment mutation, or installation. The launcher supplies an
independent 150-second process watchdog around the absolute120-second request.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
import types
import zipfile

CANDIDATE_SHA = '1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
PROVIDER_SOURCE_SHA = 'f2e250243380770389fbb7a4ce05428fe9b770a5e82cd50f0f0293a97f367d3a'
SYSTEM = 'Reply with exactly the requested JSON object. No explanation.'
CONTENT = 'Reply with {"ready":true}.'
NATIVE_BODY = {'model': 'mimo-v2.6-flash',
    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': CONTENT}],
    'response_format': {'type': 'json_object'}, 'thinking': {'type': 'disabled'}, 'max_completion_tokens': 8192}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def exact_provider(candidate):
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError('Exact V41 candidate required')
    with zipfile.ZipFile(candidate) as archive:
        raw = archive.read('frankenml_providers.py')
        decoder_raw = archive.read('frankenml_llm.py')
    if hashlib.sha256(raw).hexdigest() != PROVIDER_SOURCE_SHA:
        raise ValueError('Exact V41 provider source mismatch')
    module = types.ModuleType('_v41_probe_exact_provider')
    exec(compile(raw, 'approved_v41_zip/frankenml_providers.py', 'exec'), module.__dict__)
    # Compile only the production strict decoder from the exact archive: no model imports or fits.
    nodes = [node for node in ast.parse(decoder_raw).body
             if isinstance(node, ast.FunctionDef) and node.name == '_extract_json']
    if len(nodes) != 1: raise ValueError('Exact production decoder missing')
    namespace = {'json': json, 'math': math, 're': re, 'Any': object}
    exec(compile(ast.Module(body=nodes, type_ignores=[]),
        'approved_v41_zip/frankenml_llm.py', 'exec'), namespace)
    module.decode_response = namespace['_extract_json']
    module.decoder_source_sha256 = hashlib.sha256(decoder_raw).hexdigest()
    return module


def payload(provider, env):
    if env['OPENAI_MODEL'] != 'mimo-v2.6-flash':
        raise ValueError('Exact MiMo Flash model required')
    parameter = provider.completion_limit_parameter(env['OPENAI_BASE_URL'], env['OPENAI_MODEL'])
    selected = provider.resolve_wire_policy(env['OPENAI_BASE_URL'], env['OPENAI_MODEL'], 'fast_json')
    if parameter != 'max_completion_tokens' or selected != 'fast_json':
        raise ValueError('V41 requires native JSON-object capability, no baseline fallback')
    body, _ = provider.request_parts('chat_completions', env['OPENAI_MODEL'], '',
        'v41-three-hour-preflight', SYSTEM, CONTENT, 8192, 'default',
        output_limit_parameter=parameter, base_url=env['OPENAI_BASE_URL'], wire_policy='fast_json')
    if body != NATIVE_BODY or provider.canonical_wire_sha256(body) != canonical_sha(NATIVE_BODY):
        raise ValueError('Effective V41 native request differs from frozen policy')
    sdk_body = provider.sdk_request_arguments(body)
    expected_sdk = {k:v for k,v in body.items() if k != 'thinking'}
    expected_sdk['extra_body'] = {'thinking': {'type': 'disabled'}}
    if sdk_body != expected_sdk:
        raise ValueError('SDK thinking extension differs from exact native policy')
    return body, sdk_body


def error_metadata(exc):
    out = {'error_type': type(exc).__name__}
    status = getattr(exc, 'status_code', None)
    if type(status) is int: out['http_status'] = status
    body = getattr(exc, 'body', {})
    if isinstance(body, dict):
        error = body.get('error', body)
        if isinstance(error, dict):
            code = error.get('code')
            if isinstance(code, str) and re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', code):
                out['provider_error_code'] = code
    return out


async def request_once(client_type, env, sdk_body, headers, timeout_seconds=120.):
    async def operation():
        async with client_type(api_key=env['OPENAI_API_KEY'], base_url=env['OPENAI_BASE_URL'],
                timeout=timeout_seconds, max_retries=0, default_headers=headers) as client:
            return await client.chat.completions.create(**sdk_body)
    return await asyncio.wait_for(operation(), timeout=timeout_seconds)


def probe(candidate, credentials_path, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise FileExistsError('Probe receipt already exists; no retry')
    with output.with_suffix('.started.json').open('x') as stream:
        json.dump({'candidate_sha256': CANDIDATE_SHA, 'probe_source_sha256': sha(__file__),
            'started_utc': datetime.now(timezone.utc).isoformat(), 'attempts': 1}, stream)
    started = time.monotonic()
    receipt = {'passed': False, 'candidate_sha256': CANDIDATE_SHA,
        'probe_source_sha256': sha(__file__), 'provider_source_sha256': PROVIDER_SOURCE_SHA,
        'model': 'mimo-v2.6-flash', 'api_format': 'chat_completions', 'attempts': 1,
        'benchmark_rows_sent': False, 'credentials_saved': False, 'headers_saved': False,
        'wire_limit_parameter': 'max_completion_tokens', 'wire_limit': 8192,
        'timeout_seconds': 120., 'sdk_max_retries': 0, 'wire_policy_requested': 'fast_json',
        'wire_policy_effective': 'fast_json', 'response_format': {'type': 'json_object'},
        'thinking_mode': 'default', 'thinking_override_applied': True,
        'native_wire_sha256': canonical_sha(NATIVE_BODY)}
    try:
        provider = exact_provider(candidate)
        receipt['decoder_source_sha256'] = provider.decoder_source_sha256
        receipt['response_decoder'] = 'frankenml_llm._extract_json'
        env = json.loads(credentials_path.read_text())
        body, sdk_body = payload(provider, env)
        receipt.update(base_url_sha256=hashlib.sha256(env['OPENAI_BASE_URL'].rstrip('/').encode()).hexdigest(),
            provider_headers_sha256=hashlib.sha256(env['FRANKEN_LLM_PROVIDER_HEADERS'].encode()).hexdigest(),
            credential_envmap_sha256=sha(credentials_path))
        from openai import AsyncOpenAI
        headers = provider.transport_headers(env['OPENAI_BASE_URL'], 'v41-three-hour-preflight', env['FRANKEN_LLM_PROVIDER_HEADERS'])
        result = asyncio.run(request_once(AsyncOpenAI, env, sdk_body, headers))
        parts = provider.response_parts(result.model_dump(), 'chat_completions')
        decoded = provider.decode_response(parts['text'])
        receipt.update(response_id=parts['response_id'], response_model=parts['response_model'],
            input_tokens=parts['input_tokens'], output_tokens=parts['output_tokens'],
            stop_reason=parts['stop_reason'], passed=isinstance(decoded, dict)
                and set(decoded) == {'ready'} and decoded['ready'] is True
                and parts['stop_reason'] == 'stop' and parts['response_model'] == 'mimo-v2.6-flash')
    except Exception as exc:
        receipt.update(error_metadata(exc))
    receipt.update(wall_seconds=round(time.monotonic() - started, 3),
        completed_utc=datetime.now(timezone.utc).isoformat())
    with output.open('x') as stream:
        json.dump(receipt, stream, indent=2); stream.write('\n')
    print(json.dumps({k: receipt[k] for k in ('passed', 'attempts', 'wire_policy_effective', 'response_format', 'wall_seconds')}))
    return 0 if receipt['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--credentials-env-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    return probe(args.candidate, args.credentials_env_file, args.output)


if __name__ == '__main__': raise SystemExit(main())
