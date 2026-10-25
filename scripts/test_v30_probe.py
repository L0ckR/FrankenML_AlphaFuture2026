"""Data-free protocol tests; no live request, model fit or saved credentials."""
import json
import asyncio
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import probe_v30_provider as probe


class ProbeTests(unittest.TestCase):
    def test_exact_archive_wire_contract(self):
        archive = Path(__file__).resolve().parents[1]/"submissions/frankenml_solution_v30_rev1_tabm_fixed_flat.zip"
        provider = probe.exact_provider(archive)
        body = probe.payload(provider, {"OPENAI_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
                                        "OPENAI_MODEL": "mimo-v2.6-flash"})
        self.assertEqual(body["max_completion_tokens"], 8192)
        self.assertEqual(set(body), {"model", "messages", "max_completion_tokens"})
        self.assertEqual(body["messages"][1]["content"], 'Reply with {"ready":true}.')

    def test_changed_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"wrong.zip"; path.write_bytes(b"wrong")
            with self.assertRaises(ValueError): probe.exact_provider(path)

    def test_exception_text_and_bodies_are_never_logged(self):
        class ProviderError(Exception):
            status_code=401
            body={"error":{"code":"api_key_expired","message":"secret-token-example"}}
        result=probe.error_metadata(ProviderError("secret-token-example"))
        self.assertEqual(result,{"error_type":"ProviderError","http_status":401,"provider_error_code":"api_key_expired"})
        self.assertNotIn("secret-token-example", json.dumps(result))

    def test_absolute_deadline_cancels_slow_transport_once(self):
        calls=[]; closed=[]
        class Client:
            def __init__(self, **kwargs):
                self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.kwargs=kwargs
            async def __aenter__(self): return self
            async def __aexit__(self, *args): closed.append(True)
            async def create(self, **body):
                calls.append((self.kwargs, body))
                await asyncio.sleep(10)
        with self.assertRaises(TimeoutError):
            asyncio.run(probe.request_once(Client, {"OPENAI_API_KEY":"fixture", "OPENAI_BASE_URL":"https://fixture.invalid/v1"},
                {"model":"fixture"}, {}, timeout_seconds=.01))
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0]["max_retries"],0)
        self.assertEqual(closed,[True])


if __name__ == "__main__": unittest.main()
