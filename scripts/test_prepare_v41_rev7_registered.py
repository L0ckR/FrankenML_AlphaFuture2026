"""Only metadata and refusal paths; never executes preparation or a subprocess."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import prepare_v41_rev7_registered as wrapper

class RegisteredPrepareTests(unittest.TestCase):
    def test_credentials_and_unrelated_provider_overrides_are_not_forwarded(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'SECRET','OPENAI_BASE_URL':'private','OPENAI_MODEL':'other',
                                   'FRANKEN_LLM_WIRE_POLICY':'other','HOME':'/safe','PATH':'/bin'},clear=True):
            env=wrapper.clean_environment()
        self.assertEqual(env['HOME'],'/safe');self.assertNotIn('SECRET',json.dumps(env))
        self.assertFalse(set(env)&{'OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_MODEL','FRANKEN_LLM_WIRE_POLICY'})
    def test_child_without_registration_grant_never_executes(self):
        runner,safety=wrapper.verify_sources()
        actor=wrapper.full(safety.process(os.getpid()))
        started={'wrapper':wrapper.record(wrapper.__file__),'runner':wrapper.record(wrapper.RUNNER),
                 'candidate':wrapper.record(wrapper.CANDIDATE),'output':str(wrapper.PREPARATION),'actor':actor}
        with tempfile.TemporaryDirectory() as tmp, patch.object(wrapper,'REGISTRY',Path(tmp)), \
             patch.object(wrapper,'verify_sources',return_value=(runner,safety)), \
             patch.object(wrapper,'read',return_value=started),patch.object(wrapper.time,'monotonic',side_effect=[0,11]), \
             patch.object(wrapper.os,'execve',side_effect=AssertionError('exec forbidden')) as execute:
            with self.assertRaisesRegex(ValueError,'Registration grant missing'):wrapper.child()
            execute.assert_not_called()
    def test_grant_publication_is_complete_and_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'grant.json';value={'child':{'pid':123,'start_ticks':'456'}}
            wrapper.publish_grant(p,value)
            self.assertEqual(json.loads(p.read_text()),value)
            with self.assertRaises(FileExistsError):wrapper.publish_grant(p,{'forged':True})
            self.assertEqual(json.loads(p.read_text()),value)
            self.assertEqual(list(Path(tmp).iterdir()),[p])
    def test_existing_preparation_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'preparation_002';output.mkdir()
            with patch.object(wrapper,'PREPARATION',output),patch.object(wrapper.sys,'argv',['wrapper']), \
                 patch.object(wrapper,'verify_sources',return_value=(None,None)), \
                 patch.object(wrapper.subprocess,'Popen',side_effect=AssertionError('Popen forbidden')) as popen:
                with self.assertRaisesRegex(ValueError,'no retry'):wrapper.main()
                popen.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
