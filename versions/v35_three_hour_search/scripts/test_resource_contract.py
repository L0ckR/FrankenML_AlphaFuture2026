"""No fits/API/labels/prediction values: real metadata replay and tamper tests."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'versions/v35_three_hour_search/src')]
from versions.v35_three_hour_search.scripts import resource_contract as contract
from versions.v35_three_hour_search.scripts import audit_v35_tool_reader as reader
import frankenml_evidence_memory as memory

WORK=next((ROOT/'experiments/v34_hourly_20261024/comparison_hourly/runs/s20261028/v34/original_regression/task/frankenml_runs').glob('*'))
SHA='cd4c0836581da71ef28a0cc4fe13ba7b09c740ba5415b11adb49057886c0ed1a'

class Source:
    def __init__(self, overrides=None):self.overrides=overrides or {};self.root=WORK;self.errors=[]
    def read(self,name,default):
        if name in self.overrides:return copy.deepcopy(self.overrides[name])
        p=WORK/name
        if p.suffix not in ['.json','.jsonl']:raise AssertionError('nonmetadata read')
        if not p.exists():return default
        return json.loads(p.read_text())

class ResourceContractTests(unittest.TestCase):
    def test_numeric_duration_only_and_no_tolerance(self):
        right={'seed':20261028,'threads':8,'memory_mb':24576,'time_cap_seconds':40}
        for duration in [40,40.0]:
            left={**right,'time_cap_seconds':duration}
            self.assertTrue(contract.physical_resources_match(left,right))
            self.assertTrue(memory.physical_resources_match(left,right))
        for key in right:
            for invalid in [True,False,None,'40',float('nan'),float('inf'),-1,0,40.0000000001]:
                bad={**right,key:invalid}
                self.assertFalse(contract.physical_resources_match(bad,right),(key,invalid))
                self.assertFalse(memory.physical_resources_match(bad,right),(key,invalid))
        for key in ['seed','threads','memory_mb']:
            self.assertFalse(contract.physical_resources_match({**right,key:float(right[key])},right))

    def setUp(self):
        reader.V32_ARCHIVE_SHA256=SHA
        self.base,_,_=reader._readers(SHA)
        reader._install_cache_pair_reader(self.base)
        source=Source();self.results=source.read('research_results.json',[])
        self.result=next(x for x in self.results if x['trial_id']=='research_000')
        self.trials={r['trial_id']:r for r in source.read('trials.json',[])}
        self.candidate=self.trials[self.result['action']['trial_id']]
        self.anchor=self.trials[self.result['action']['baseline_trial_id']]
        self.hashes=[r['split_hash'] for r in self.result['evaluations']['candidate']]
        self.row=self.result['evaluations']['candidate'][0]
        self.path='research_fits/'+self.row['fit_trial_id']+'/evidence.json'

    def check_pair(self,source=None,result=None):
        return self.base._pair(result or self.result,self.candidate,self.anchor,self.hashes,'rmse',source or Source())

    def test_real_old_failure_is_exact_integer_float_representation_only(self):
        evidence=Source().read(self.path,{})
        self.assertIs(type(evidence['execution_settings']['time_cap_seconds']),float)
        self.assertIs(type(self.row['execution_identity']['time_cap_seconds']),int)
        with self.assertRaisesRegex(ValueError,'physical_paired_fit_unverified'):
            self.base._v35_raw_pair(self.result,self.candidate,self.anchor,self.hashes,'rmse',Source())
        proof=self.check_pair();self.assertEqual(proof['research_id'],'research_000')

    def test_changed_resources_rejected_even_with_rehashed_source(self):
        for key in ['seed','threads','memory_mb','time_cap_seconds']:
            fit=Source().read(self.path,{})
            fit['execution_settings'][key]+=1
            result=copy.deepcopy(self.result)
            row=result['evaluations']['candidate'][0]
            row['source_record_sha256']=reader.canonical_sha(fit)
            with self.assertRaises(ValueError,msg=key):self.check_pair(Source({self.path:fit}),result)

    def test_changed_recipe_split_status_or_completion_rejected(self):
        for key,value in [('split_hash','0'*64),('effective_config',{}),('candidate',{}),
                          ('status','error'),('training_completed',False)]:
            fit=Source().read(self.path,{});fit[key]=value
            result=copy.deepcopy(self.result);result['evaluations']['candidate'][0]['source_record_sha256']=reader.canonical_sha(fit)
            with self.assertRaises(ValueError,msg=key):self.check_pair(Source({self.path:fit}),result)

    def test_changed_source_hash_rejected(self):
        result=copy.deepcopy(self.result);result['evaluations']['candidate'][0]['source_record_sha256']='0'*64
        with self.assertRaises(ValueError):self.check_pair(result=result)

    def test_independent_resource_identity_and_fold_tamper_rejected(self):
        for kind in ['resources','split','hash','score']:
            result=copy.deepcopy(self.result);row=result['evaluations']['candidate'][0]
            if kind=='resources':row['execution_identity']['time_cap_seconds']+=1;row['execution_identity_sha256']=reader.canonical_sha(row['execution_identity'])
            elif kind=='split':row['split_hash']='0'*64
            elif kind=='hash':row['execution_identity_sha256']='0'*64
            else:row['score']+=1
            with self.assertRaises(ValueError,msg=kind):self.check_pair(result=result)

    def test_source_pins_reject_unreviewed_reader(self):
        original=self.base.__file__;self.base.__file__=__file__
        try:
            with self.assertRaisesRegex(ValueError,'source_changed'):contract.install_pair_reader(self.base)
        finally:self.base.__file__=original

if __name__=='__main__':unittest.main()
