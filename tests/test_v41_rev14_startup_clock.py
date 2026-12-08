"""Credential-free, model-free startup/grant adversarial metadata tests."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('startup_clock', ROOT/'scripts/v41_rev14_startup_clock.py')
clock = importlib.util.module_from_spec(spec); spec.loader.exec_module(clock)


class StartupClock(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.host = {'boot_id':'test-boot','namespace':'pid:[1]'}
        self.identities = [{'pid':n,'start_ticks':str(n*10),**self.host} for n in (1,2,3,4)]
        self.binding = {'protocol_sha256':'1'*64,'authorization_sha256':'2'*64,'candidate_sha256':'3'*64,
                        'host':self.host,'supervisor':self.identities[0],'watcher':self.identities[1]}
        self.start = clock.make_startup_clock(1000000, 5000)
        self.tasks = ['regression','classification']
        self.records = [clock.make_prepared(self.start,self.binding,role,identity,'f'*64,1000050,5050)
                        for role,identity in zip(['supervisor',*self.tasks],[self.identities[0],*self.identities[2:]])]
        self.alive = lambda identity: identity in self.identities

    def grant(self, path=None, now=1000057.47, mono=5057.47, records=None, alive=None):
        return clock.create_grant(path or self.path/'grant.json',self.start,self.binding,
                                  records if records is not None else self.records,self.tasks,now,mono,alive or self.alive)

    def dispatch(self, grant, now=None, mono=None, identity=None, path=None):
        return clock.claim_dispatch(path or self.path/'dispatch.json',grant,self.start,self.binding,self.tasks,
            'regression',identity or self.identities[2],now if now is not None else grant['granted_at']+1,
            mono if mono is not None else grant['granted_monotonic']+1,self.alive)

    def test_expensive_preparation_does_not_reduce_task_budget(self):
        # Reproduces57.47s supervisor checks, after unrelated long frozen prep.
        grant=self.grant(now=1000857.47,mono=5857.47)
        claim=self.dispatch(grant)
        self.assertEqual(claim['task_deadline_monotonic']-claim['claimed_monotonic'],10800)
        self.assertEqual(grant['hard_deadline_monotonic']-grant['granted_monotonic'],11160)
        self.assertLessEqual(grant['hard_deadline_monotonic']-self.start['started_monotonic'],12060)

    def test_startup_expired_consumes_grant_without_recreation(self):
        with self.assertRaises(clock.StartupError):self.grant(now=1000901,mono=5901)
        self.assertEqual(json.loads((self.path/'grant.json').read_text())['status'],'REJECTED')
        with self.assertRaises(clock.StartupError):self.grant(now=1000057,mono=5057)

    def test_missing_wrapper_blocks_both(self):
        with self.assertRaises(clock.StartupError):self.grant(records=self.records[:-1])

    def test_stale_readiness_protocol_blocks_both(self):
        records=copy.deepcopy(self.records);records[2]['binding_sha256']='a'*64
        with self.assertRaises(clock.StartupError):self.grant(records=records)

    def test_incomplete_checks_block_grant(self):
        records=copy.deepcopy(self.records);records[2]['checks_complete']=False
        with self.assertRaises(clock.StartupError):self.grant(records=records)

    def test_future_prepared_record_fails(self):
        records=copy.deepcopy(self.records);records[2]=clock.make_prepared(self.start,self.binding,self.tasks[1],self.identities[3],'f'*64,1000100,5100)
        with self.assertRaises(clock.StartupError):self.grant(records=records)

    def test_missing_watcher_blocks_grant(self):
        with self.assertRaises(clock.StartupError):self.grant(alive=lambda i:i!=self.identities[1])

    def test_other_wrapper_must_still_be_alive_at_grant(self):
        with self.assertRaises(clock.StartupError):self.grant(alive=lambda i:i!=self.identities[3])

    def test_duplicate_grant_never_replaces_original(self):
        self.grant();original=(self.path/'grant.json').read_bytes()
        with self.assertRaises(clock.StartupError):self.grant()
        self.assertEqual((self.path/'grant.json').read_bytes(),original)

    def test_empty_consumption_marker_is_not_retried(self):
        clock.claim_marker_path(self.path/'grant.json').touch()
        with self.assertRaises(clock.StartupError):self.grant()
        self.assertFalse((self.path/'grant.json').exists())

    def test_public_json_absent_until_atomic_publication(self):
        original=clock._publish;seen=[]
        def paused(path,value):
            self.assertTrue(clock.claim_marker_path(path).exists());self.assertFalse(Path(path).exists())
            seen.append(True);return original(path,value)
        with patch.object(clock,'_publish',side_effect=paused):grant=self.grant()
        self.assertEqual(seen,[True]);self.assertEqual(json.loads((self.path/'grant.json').read_text()),grant)

    def test_exact_sixty_second_boundary_allowed(self):
        grant=self.grant();claim=self.dispatch(grant,mono=grant['dispatch_deadline_monotonic'],now=grant['dispatch_deadline_at'])
        self.assertEqual(claim['task_deadline_monotonic']+300,grant['hard_deadline_monotonic'])

    def test_late_wrapper_rejected_and_claim_consumed(self):
        grant=self.grant()
        with self.assertRaises(clock.StartupError):self.dispatch(grant,mono=grant['dispatch_deadline_monotonic']+.001)
        with self.assertRaises(clock.StartupError):self.dispatch(grant)
        self.assertEqual(json.loads((self.path/'dispatch.json').read_text())['status'],'REJECTED')

    def test_wall_rollback_does_not_extend_monotonic_window(self):
        grant=self.grant()
        with self.assertRaises(clock.StartupError):self.dispatch(grant,now=1,mono=grant['dispatch_deadline_monotonic']+1)
        self.assertEqual(grant['dispatch_deadline_monotonic'],grant['granted_monotonic']+60)

    def test_wall_jump_does_not_shorten_or_change_fixed_monotonic_budget(self):
        grant=self.grant();claim=self.dispatch(grant,now=999999999,mono=grant['granted_monotonic']+2)
        self.assertEqual(claim['task_deadline_monotonic'],grant['granted_monotonic']+10802)
        self.assertEqual(claim['hard_deadline_monotonic'],grant['hard_deadline_monotonic'])

    def test_monotonic_reversal_rejected(self):
        grant=self.grant()
        with self.assertRaises(clock.StartupError):self.dispatch(grant,mono=grant['granted_monotonic']-1)

    def test_old_host_rejected(self):
        grant=self.grant();bad=copy.deepcopy(self.binding);bad['host']['boot_id']='new-boot'
        with self.assertRaises(clock.StartupError):clock.validate_grant(grant,self.start,bad,self.tasks)

    def test_owner_hash_and_authorization_changes_rejected(self):
        grant=self.grant()
        for key in ('protocol_sha256','authorization_sha256','candidate_sha256'):
            bad=copy.deepcopy(self.binding);bad[key]='a'*64
            with self.assertRaises(clock.StartupError):clock.validate_grant(grant,self.start,bad,self.tasks)
        bad=copy.deepcopy(self.binding);bad['supervisor']['start_ticks']='12345'
        with self.assertRaises(clock.StartupError):clock.validate_grant(grant,self.start,bad,self.tasks)

    def test_grant_metadata_remains_valid_after_processes_exit(self):
        grant=self.grant();self.identities.clear()
        self.assertEqual(clock.validate_grant(grant,self.start,self.binding,self.tasks),grant)

    def test_dispatch_requires_watcher_and_supervisor_alive(self):
        grant=self.grant()
        for index in (0,1):
            with self.assertRaises(clock.StartupError):
                clock.validate_dispatch(grant,self.start,self.binding,self.tasks,'regression',self.identities[2],
                    grant['granted_at']+1,grant['granted_monotonic']+1,lambda i:i!=self.identities[index])

    def test_pid_reuse_cannot_claim_dispatch(self):
        grant=self.grant();identity=dict(self.identities[2],start_ticks='999')
        with self.assertRaises(clock.StartupError):self.dispatch(grant,identity=identity)

    def test_duplicate_dispatch_never_reexecutes(self):
        grant=self.grant();self.dispatch(grant);original=(self.path/'dispatch.json').read_bytes()
        with self.assertRaises(clock.StartupError):self.dispatch(grant)
        self.assertEqual((self.path/'dispatch.json').read_bytes(),original)

    def test_tampered_deadline_and_renewed_startup_rejected(self):
        grant=self.grant();bad=copy.deepcopy(grant);bad['hard_deadline_monotonic']+=1
        with self.assertRaises(clock.StartupError):clock.validate_grant(bad,self.start,self.binding,self.tasks)
        renewed=clock.make_startup_clock(1000100,5100)
        with self.assertRaises(clock.StartupError):clock.validate_grant(grant,renewed,self.binding,self.tasks)

    def test_no_simulated_execution_gate_before_grant_consumption(self):
        executed=[]
        with self.assertRaises(clock.StartupError):self.dispatch({'status':'PENDING'},now=1000057,mono=5057)
        self.assertEqual(executed,[])
        grant=self.grant();self.dispatch(grant,path=self.path/'fresh_dispatch.json');executed.append('stub_only')
        self.assertEqual(executed,['stub_only'])


if __name__=='__main__':unittest.main()
