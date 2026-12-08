"""Focused metadata-only constructor reuse, retirement and unchanged guards."""
import ast
import copy
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
h=load('v41_rev9_prerequisites');r=load('run_v41_rev9_comparison')

class MetadataPreparationTests(unittest.TestCase):
    def setUp(self):
        for blocker in (patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
            patch.object(subprocess,'Popen',side_effect=AssertionError('No child execution')),
            patch.object(os,'kill',side_effect=AssertionError('No signals'))):
            blocker.start();self.addCleanup(blocker.stop)
    def test_exact_candidate_and_raw_historical_constructor_reuse(self):
        value=h.constructor_equivalence();self.assertEqual(value,h.old_runner().read(h.OUT/'constructor_reuse_001.json'))
        self.assertEqual(value['unchanged_modules'],57);self.assertEqual(value['new_constructors'],0)
        self.assertNotEqual(value['historical_archive']['sha256'],value['candidate_archive']['sha256'])
        archives={'v41':{**value['candidate_archive'],'source_files':value['candidate_source_files']}}
        prior=h.previous_plan();self.assertEqual(r.validate_contracts(prior['contracts_file']['path'],archives,prior['cases']),prior['contracts'])
    def test_source_inventory_or_candidate_mutation_rejected(self):
        value=h.constructor_equivalence();archive={**value['candidate_archive'],'source_files':value['candidate_source_files']}
        for key in ('sha256','source_files'):
            changed=copy.deepcopy(archive);changed[key]='wrong' if key=='sha256' else {}
            with self.assertRaises(ValueError):h.validate_constructor_reuse({'v41':changed})
    def test_current_24_and_retired_kernel_360_stay_distinct(self):
        value=h.expected_machine_budget(h.host_helper().host())
        self.assertEqual(value,h.old_runner().read(h.OUT/'machine_readiness_final.json'))
        self.assertEqual(len(value['historical_registered_identities']),360)
        self.assertEqual(len(value['registered_processes']),24)
        self.assertFalse(value['new_wave_authorized_by_this_readiness'])
        self.assertTrue(all(set(row)=={'pid','start_ticks'} for row in value['registered_processes']))
    def test_current_live_identity_blocks_even_with_retirement_receipt(self):
        with patch.object(h,'current_identity_present',return_value=True),self.assertRaisesRegex(ValueError,'remains alive'):
            h.expected_machine_budget(h.host_helper().host())
    def test_unexpected_boot_and_namespace_rejected(self):
        current=h.host_helper().host()
        for key in ('boot_id','pid_namespace'):
            with self.assertRaises(ValueError):h.expected_machine_budget({**current,key:'unexpected'})
    def test_original_or_cancelled_clock_mutation_rejected(self):
        current=h.host_helper().host();value=h.expected_machine_budget(current)
        for key in ('deadline_utc','canceled_predecessor_deadline_utc'):
            changed=copy.deepcopy(value);changed[key]='2099-01-01T00:00:00+00:00'
            with self.assertRaises(ValueError):h.validate_machine_budget(changed,current)
    def test_wrong_proof_pins_rejected(self):
        with patch.object(h,'FUNCTIONAL_SHA','0'*64),self.assertRaises(ValueError):h.bounded_evidence()
        with patch.object(h,'CANCEL_SHA','0'*64),self.assertRaises(ValueError):h.expected_machine_budget(h.host_helper().host())
    def test_no_implicit_constructor_or_authorization(self):
        with self.assertRaisesRegex(ValueError,'constructors are forbidden'):r.prepare(None)
        self.assertFalse(r.USER_EXTENSION_PATH.exists());self.assertFalse(r.PROTOCOL_OUTPUT.exists())
        self.assertFalse((h.OUT/'live_tracing').exists())
    def test_execution_deadline_barrier_promotion_ast_unchanged(self):
        before=ast.parse((HERE/'run_v41_rev8_comparison.py').read_text().replace('v41_rev8','v41_rev9').replace('audit_v41_rev13_tools.py','audit_v41_rev14_tools.py'))
        after=ast.parse((HERE/'run_v41_rev9_comparison.py').read_text())
        functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
        a,b=functions(before),functions(after)
        for name in ('launch','suite','attempt','probe','validate_probe','completed','evaluate','promotion','ready',
            'require_monitor','dispatch_batches','terminal','wait_batch','abort_pending','validate_user_extension','effective_deadline'):
            self.assertEqual(a[name],b[name],name)
    def test_monitor_guards_and_probe_wire_unchanged(self):
        for name in ('watch_v41_rev8_trace.py','v41_rev8_monitor_safety_v2.py','observe_v41_rev8_early_chain.py','export_frankenml_trace_v41_rev8.py'):
            expected=(HERE/name).read_text().replace('v41_rev8','v41_rev9').replace('audit_v41_rev13_tools.py','audit_v41_rev14_tools.py')
            self.assertEqual(expected,(HERE/name.replace('rev8','rev9')).read_text())
        expected=(HERE/'probe_v41_rev8_provider.py').read_text().replace('6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179',h.CANDIDATE)
        self.assertEqual(expected,(HERE/'probe_v41_rev9_provider.py').read_text())

if __name__=='__main__':unittest.main(verbosity=2)
