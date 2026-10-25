"""Synthetic source-bound rejection metadata checks; no learners or network."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import audit_v41_tools as audit

class PrefitTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.work=Path(self.tmp.name);self.directory=self.work/'trials'/'t001_1234abcd';self.directory.mkdir(parents=True)
        self.split='a'*64
    def save(self,name,value):
        path=self.directory/name;path.write_text(json.dumps(value));return path
    def fixture(self):
        candidate={'family':'gaussian_nb','params':{},'features':{}}
        request={'candidate':candidate,'seed':20261028}
        self.save('candidate.json',candidate);request_path=self.save('request.json',request)
        execution={'status':'ok','returncode':0};self.save('execution.json',execution)
        admission={'status':'rejected','kind':'gaussian_dense_cells','scope':'whole_recipe','quality_measured':False,'reason':'dense limit',
            'preparation_completed':True,'fit_only_preprocessing':True,'supervised_estimator_fits':0,
            'cleaning_detector_fits':0,'maximum_dense_cells':8000000,'encoded_features':190,
            'partitions':[{'rows':47373,'encoded_features':190,'dense_cells':47373*190}]}
        isolation={'sandboxed':True,'filesystem_isolated':True,'network_isolated':True}
        result={'status':'rejected','preparation_completed':True,'training_started':False,'training_completed':False,'isolation':isolation,
            'prediction_artifacts_created':False,'request_sha256':audit.file_sha(request_path),'admission':admission}
        self.save('result.json',result)
        row={'trial_id':self.directory.name,'path':str(self.directory),'candidate':candidate,'status':'rejected',
            'purpose':'primary_search','split_hash':self.split,'worker_started':True,'preparation_completed':True,
            'training_started':False,'training_completed':False,'score':None,'utility':None,'admission':admission,'execution':execution,
            'worker_isolation':copy.deepcopy(isolation)}
        self.save('evidence.json',row)
        (self.work/'trials.json').write_text(json.dumps([row]))
        (self.work/'events.jsonl').write_text(json.dumps({'event':'trial_rejected','trial_id':row['trial_id'],
            'status':'rejected','worker_started':True,'training_started':False,'training_completed':False,'quality_measured':False})+'\n')
        return row,result
    def proof(self):return audit.prefit_rejection_audit(self.work,strict_json=json.loads,primary_split_hash=self.split)
    def test_genuine_estimator_free_rejection_is_not_a_fit(self):
        self.fixture();r=self.proof();self.assertTrue(r['passed'],r);self.assertEqual(len(r['verified']),1)
    def test_training_prediction_request_split_and_exit_mutations_fail(self):
        for mutation in ('training','prediction','request','split','exit','count','not_over_cap','unknown_kind','failed','isolation'):
            with self.subTest(mutation=mutation):
                (self.directory/'predictions.npz').unlink(missing_ok=True)
                row,result=self.fixture()
                if mutation=='training':result['training_started']=True
                if mutation=='prediction':(self.directory/'predictions.npz').write_bytes(b'contents must never be read')
                if mutation=='request':result['request_sha256']='b'*64
                if mutation=='split':row['split_hash']='b'*64
                if mutation=='exit':row['execution']['returncode']=1;self.save('execution.json',row['execution'])
                if mutation=='count':row['admission']['partitions'][0]['dense_cells']=1
                if mutation=='not_over_cap':row['admission']['partitions'][0].update(rows=1,dense_cells=190)
                if mutation=='unknown_kind':row['admission']['kind']='invented'
                if mutation=='failed':row['failure']={'category':'worker_execution'}
                if mutation=='isolation':result['isolation']['network_isolated']=False
                self.save('result.json',result);self.save('evidence.json',row)
                (self.work/'trials.json').write_text(json.dumps([row]))
                self.assertFalse(self.proof()['passed'],mutation)
    def test_successful_rows_are_not_reclassified_as_admission(self):
        row,result=self.fixture();row['status']='ok';self.save('evidence.json',row)
        (self.work/'trials.json').write_text(json.dumps([row]))
        self.assertEqual(self.proof()['verified'],[])
    def test_ambiguous_trial_ids_fail_closed(self):
        row,_=self.fixture();(self.work/'trials.json').write_text(json.dumps([row,row]))
        with self.assertRaisesRegex(ValueError,'ambiguous_prefit_trial_index'):self.proof()

if __name__=='__main__':unittest.main()
