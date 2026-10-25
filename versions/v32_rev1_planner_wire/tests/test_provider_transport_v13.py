"""Configured transport routing must not change the organizer's API contract."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_providers import transport_headers, request_parts


class TransportTests(unittest.TestCase):
    def test_default_is_unchanged(self):
        self.assertEqual(transport_headers('https://example.test/v1', 'run'), {})
        body, headers = request_parts('chat_completions', 'model', 'secret', 'run', 'system', 'user', 100)
        self.assertEqual(set(body), {'model', 'messages'})
        self.assertEqual(headers, {})

    def test_explicit_go_routing_uses_own_agent_identity_and_stable_session(self):
        headers = transport_headers('https://opencode.ai/zen/go/v1', 'frankenml-test', 'opencode_go')
        self.assertEqual(headers['x-opencode-session'], 'frankenml-test')
        self.assertTrue(headers['User-Agent'].startswith('FrankenML'))
        self.assertNotIn('Authorization', headers)

    def test_rejects_wrong_destination_and_header_injection(self):
        for url in ('http://opencode.ai/zen/go/v1', 'https://evil.test/zen/go/v1',
                    'https://opencode.ai/other', 'https://user:password@opencode.ai/zen/go/v1',
                    'https://opencode.ai/zen/go/v1evil', 'https://opencode.ai/zen/go/v1?token=bad'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                transport_headers(url, 'run', 'opencode_go')
        with self.assertRaises(ValueError):
            transport_headers('https://opencode.ai/zen/go/v1', 'run\r\nx-bad: 1', 'opencode_go')


if __name__ == '__main__':
    unittest.main()
