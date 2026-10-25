import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('queue_under_test',Path(__file__).with_name('frankenml_manual_research_queue.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class QueueTests(unittest.TestCase):
    def test_existing_intent_forbids_duplicate_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'launch_intent.json').write_text('{}')
            with patch.object(module,'validate',return_value={}),patch.object(module.subprocess,'Popen') as popen:
                with self.assertRaisesRegex(ValueError,'no duplicate'):
                    module.launch(root/'research_plan.json')
                popen.assert_not_called()

    def test_environment_contains_no_provider_credentials(self):
        with patch.dict(module.os.environ,{'OPENAI_API_KEY':'not-a-key','OPENAI_BASE_URL':'example','FRANKEN_LLM':'1'}):
            env=module.environment({'pythonpath':'/tmp/study'})
        self.assertFalse(any(k.startswith(('OPENAI_','FRANKEN_')) for k in env))
        self.assertEqual(env['HF_HUB_OFFLINE'],'1')

    def test_command_failure_stops_subsequent_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'classification').mkdir()
            plan={'jobs':[{'name':'classification','cpus':[0], 'commands':[['first'],['second']]}],
                  'repository':tmp,'pythonpath':tmp}
            with patch.object(module,'validate',return_value=plan),patch.object(module.os,'sched_setaffinity'),patch.object(module.subprocess,'run') as run:
                run.return_value.returncode=4
                self.assertEqual(module.job_run(root/'research_plan.json','classification'),4)
                self.assertEqual(run.call_count,1)

    def test_changed_boot_is_rejected_before_files(self):
        with patch.object(module,'read',return_value={'host_namespace':{'boot_id':'old'}}),patch.object(module,'namespace',return_value={'boot_id':'new'}),patch.object(module,'sha') as sha:
            with self.assertRaisesRegex(ValueError,'Host namespace'):
                module.validate('/tmp/unread')
            sha.assert_not_called()

if __name__=='__main__':unittest.main()
