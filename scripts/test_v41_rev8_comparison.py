"""Reboot-boundary negative tests; no model fits, network, or process signals."""
import ast
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

h=load('v41_rev8_host_transition');r=load('run_v41_rev8_comparison')

class HostTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.expected=h.expected_transition(h.host())
    def test_01_exact_current_host_transition(self):
        self.assertEqual(h.validate_transition(self.expected,h.host()),self.expected)
        self.assertEqual(self.expected['historical_identity_count'],360)
    def test_02_same_old_boot_rejected(self):
        with self.assertRaisesRegex(ValueError,'Exact new host'):h.validate_transition(self.expected,h.OLD_HOST)
    def test_03_third_boot_rejected(self):
        current={**h.NEW_HOST,'boot_id':'another-boot'}
        with self.assertRaisesRegex(ValueError,'Exact new host'):h.validate_transition(self.expected,current)
    def test_04_wrong_namespace_rejected(self):
        current={**h.NEW_HOST,'pid_namespace':h.OLD_HOST['pid_namespace']}
        with self.assertRaisesRegex(ValueError,'Exact new host'):h.validate_transition(self.expected,current)
    def test_05_missing_interrupted_root_rejected(self):
        changed=copy.deepcopy(self.expected);changed['historical_registered_identities'].pop()
        with self.assertRaisesRegex(ValueError,'supplement differs'):h.validate_transition(changed,h.NEW_HOST)
    def test_06_preserved_clock_mutation_rejected(self):
        changed=copy.deepcopy(self.expected);changed['original_clock']['deadline_utc']='2099-01-01T00:00:00+00:00'
        with self.assertRaisesRegex(ValueError,'supplement differs'):h.validate_transition(changed,h.NEW_HOST)
    def test_07_completion_relabel_rejected(self):
        changed=copy.deepcopy(self.expected);changed['old_series_completed']=True
        with self.assertRaisesRegex(ValueError,'supplement differs'):h.validate_transition(changed,h.NEW_HOST)
    def test_08_current_identities_cannot_be_implicitly_retired(self):
        identity={'pid':42,'start_ticks':'123','boot_id':h.NEW_HOST['boot_id'],'namespace':h.NEW_HOST['pid_namespace']}
        with self.assertRaisesRegex(ValueError,'proved retired kernel'):h.retired_by_kernel_change(identity,h.NEW_HOST)
    def test_09_numeric_pid_reuse_does_not_query_or_signal_proc(self):
        old={'pid':42,'start_ticks':'123','boot_id':h.OLD_HOST['boot_id'],'namespace':h.OLD_HOST['pid_namespace']}
        with patch('os.kill',side_effect=AssertionError('No old PID signals')),patch.object(Path,'read_text',side_effect=AssertionError('No current PID lookup')):
            self.assertTrue(h.retired_by_kernel_change(old,h.NEW_HOST))
    def test_10_changed_evidence_pin_rejected(self):
        changed=copy.deepcopy(self.expected);changed['evidence_files'][0]['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'supplement differs'):h.validate_transition(changed,h.NEW_HOST)
    def test_11_constructor_repeat_disabled(self):
        with self.assertRaisesRegex(ValueError,'constructors are forbidden'):r.prepare(None)
    def test_12_production_current_host_guard_not_rebound(self):
        source=(HERE/'run_v41_rev8_comparison.py').read_text()
        self.assertNotIn('namespace_identity =',source)
        self.assertIn('current=old.namespace_identity()',source)
        self.assertIn('old.assert_process_namespace(plan)',source)
    def test_13_execution_and_quality_functions_byte_ast_equal(self):
        names=('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
               'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending')
        before=ast.parse((HERE/'run_v41_rev7_comparison.py').read_text().replace('v41_rev7','v41_rev8'))
        after=ast.parse((HERE/'run_v41_rev8_comparison.py').read_text())
        funcs=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
        old,new=funcs(before),funcs(after)
        for name in names:self.assertEqual(old[name],new[name],name)
    def test_14_monitor_execution_guards_unchanged(self):
        for previous,current in [('v41_rev7_monitor_safety_v2.py','v41_rev8_monitor_safety_v2.py'),
              ('watch_v41_rev7_trace.py','watch_v41_rev8_trace.py'),
              ('observe_v41_rev7_early_chain.py','observe_v41_rev8_early_chain.py'),
              ('export_frankenml_trace_v41_rev7.py','export_frankenml_trace_v41_rev8.py')]:
            self.assertEqual((HERE/previous).read_text().replace('v41_rev7','v41_rev8'),(HERE/current).read_text())
    def test_15_probe_wire_identical(self):
        self.assertEqual((HERE/'probe_v41_rev7_provider.py').read_bytes(),(HERE/'probe_v41_rev8_provider.py').read_bytes())

if __name__=='__main__':unittest.main(verbosity=2)
