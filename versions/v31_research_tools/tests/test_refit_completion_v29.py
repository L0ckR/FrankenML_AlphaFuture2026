"""A linear refit cannot replace a saved converged model with an unfinished solver."""
from pathlib import Path
import sys, unittest, tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
import test_refit_quality_guard_v18 as fixture

class LinearRefitContract(unittest.TestCase):
    def test_optimizer_cap_is_preserved_and_unconverged_refit_does_not_publish(self):
        for family in ('linear','text_linear'):
            with self.subTest(family=family),tempfile.TemporaryDirectory() as d:
                e=fixture.RefitQualityGuardTests().engine(d,[np.arange(20.)],[1.],task_type='regression',families=[family])
                e._supervised_guard_enabled=True
                e.successes[0][0]['candidate']['params']={'max_iter':300,'best_iteration':53}
                # select fixture already holds same candidate object.
                e.best_state['members'][0]['candidate']['params']={'max_iter':300,'best_iteration':53}
                original_select=e.select
                def select(**kw):
                    result=original_select(**kw)
                    result['members'][0]['candidate']['params']={'max_iter':300,'best_iteration':53}
                    result['members'][0]['best_iteration']=53
                    return result
                e.select=select
                def worker(candidate,trial_id,allowance,full):
                    self.assertEqual(candidate['params']['max_iter'],300)
                    self.assertNotIn('best_iteration',candidate['params'])
                    key='text_solver' if family=='text_linear' else 'linear_solver'
                    return {'trial_id':trial_id,'status':'ok','best_iteration':300,
                        'actual_training_rows':100,'actual_training_target_rows':100,'actual_validation_rows':0,
                        'metadata':{key:{'converged':False},'cooperative_deadline_reached':False}},None,np.arange(20.)
                e.run_trial=worker;e.finalize()
                self.assertFalse(e.writes)
                for name,digest in e.initial_hashes.items():self.assertEqual(fixture.sha(e.directory/name),digest)
                self.assertEqual(e.refit_records[0]['status'],'incomplete_refit')
                self.assertFalse(e.refit_records[0]['refit_completion']['complete'])
                self.assertFalse(e.refit_records[0]['refit_completion']['solver_converged'])

if __name__=='__main__':unittest.main()
