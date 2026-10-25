import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from frankenml_providers import resolve_wire_policy, request_parts, sdk_request_arguments

class WireDefault(unittest.TestCase):
    def test_exact_known_routes_only(self):
        for base in ('https://opencode.ai/inference/go/openai/v1', 'https://opencode.ai/zen/go/v1', 'https://api.xiaomimimo.com/v1'):
            self.assertEqual(resolve_wire_policy(base, 'mimo-v2.6-flash'), 'fast_json')
            self.assertEqual(resolve_wire_policy(base, 'mimo-v2.6-flash', 'json_mode'), 'json_mode')
            self.assertEqual(resolve_wire_policy(base, 'mimo-v2.6-flash', 'baseline'), 'baseline')
        for base, model in (('https://example.org/v1', 'mimo-v2.6-flash'), ('https://opencode.ai/zen/go/v1', 'another-model'), ('https://opencode.ai/zen/go/v1?x=1', 'mimo-v2.6-flash')):
            self.assertEqual(resolve_wire_policy(base, model), 'baseline')
            with self.assertRaises(ValueError):
                resolve_wire_policy(base, model, 'fast_json')

    def test_native_fields_and_sdk_lowering(self):
        body, headers = request_parts('chat_completions', 'mimo-v2.6-flash', '', 'test', 'Return JSON', '{}', 8192, output_limit_parameter='max_completion_tokens', base_url='https://opencode.ai/inference/go/openai/v1')
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertEqual(body['thinking'], {'type': 'disabled'})
        self.assertEqual(body['max_completion_tokens'], 8192)
        self.assertNotIn('reasoning_effort', body)
        args = sdk_request_arguments(body)
        self.assertEqual(args['extra_body'], {'thinking': {'type': 'disabled'}})
        self.assertNotIn('thinking', args)
        self.assertEqual(headers, {})

if __name__ == '__main__': unittest.main()
