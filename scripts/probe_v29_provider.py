"""One bounded credential-safe live provider probe, with no benchmark data."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--credentials-env-file', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('A probe receipt already exists')
    env = json.loads(args.credentials_env_file.read_text())
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'versions/v29_sequential/src'))
    from frankenml_providers import response_parts, transport_headers
    from openai import OpenAI
    started = time.monotonic()
    receipt = {'model': env['OPENAI_MODEL'], 'api_format': 'chat_completions',
        'provider_headers': env['FRANKEN_LLM_PROVIDER_HEADERS'],
        'credential_envmap_sha256': hashlib.sha256(args.credentials_env_file.read_bytes()).hexdigest(),
        'base_url_sha256': hashlib.sha256(env['OPENAI_BASE_URL'].rstrip('/').encode()).hexdigest(),
        'benchmark_rows_sent': False, 'credentials_saved': False, 'attempts': 1,
        'passed': False, 'probe_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        with OpenAI(api_key=env['OPENAI_API_KEY'], base_url=env['OPENAI_BASE_URL'],
                timeout=50., max_retries=0, default_headers=transport_headers(
                    env['OPENAI_BASE_URL'], 'v29-hourly-preflight', env['FRANKEN_LLM_PROVIDER_HEADERS'])) as client:
            result = client.chat.completions.create(model=env['OPENAI_MODEL'], messages=[
                {'role': 'system', 'content': 'Reply with exactly the JSON object requested. No explanation.'},
                {'role': 'user', 'content': 'Reply with {"ready":true}.'}])
        parts = response_parts(result.model_dump(), 'chat_completions')
        receipt.update(response_id=parts['response_id'], response_model=parts['response_model'],
            input_tokens=parts['input_tokens'], output_tokens=parts['output_tokens'],
            passed=json.loads(parts['text']) == {'ready': True})
    except Exception as exc:
        receipt['error_type'] = type(exc).__name__
        status = getattr(exc, 'status_code', None)
        if isinstance(status, int):
            receipt['http_status'] = status
        body = getattr(exc, 'body', {})
        if isinstance(body, dict):
            error = body.get('error', body)
            if isinstance(error, dict):
                code = error.get('code')
                if isinstance(code, str) and re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', code):
                    receipt['provider_error_code'] = code
    receipt['wall_seconds'] = round(time.monotonic() - started, 3)
    receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(json.dumps(receipt))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
