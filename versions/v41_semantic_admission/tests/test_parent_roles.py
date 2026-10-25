import copy,json,os,pathlib,sys,tempfile,time,unittest
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from frankenml_llm import Planner
class ParentRoles(unittest.TestCase):
 def test_immutable_composition_is_evidence_not_editable_parent(self):
  model={'family':'lightgbm','params':{'n_estimators':100},'features':{},'target_transform':'none','class_weight_power':0.}
  ensemble={'family':'llm_ensemble','params':{},'features':{},'ensemble':{'method':'blend','weights':[.5,.5],'members':[{'trial_id':'a','recipe':copy.deepcopy(model)},{'trial_id':'b','recipe':copy.deepcopy(model)}]}}
  rows=[{'trial_id':'best_blend','status':'ok','candidate':ensemble,'score':10.,'utility':-10.},{'trial_id':'a','status':'ok','candidate':model,'score':11.,'utility':-11.}]
  before=copy.deepcopy(rows)
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline'},clear=True):
   p=Planner({'task_type':'regression','metric':'rmse'},pathlib.Path(d),time.monotonic()+10800,enabled=False,loop='adaptive')
   payload=p._compact_payload({},rows,rows,9000,{})
   self.assertEqual(payload['parent_ids'],['a'])
   measured=next(x for x in payload['evidence'] if x['trial_id']=='best_blend')
   self.assertEqual(measured['candidate']['ensemble'],ensemble['ensemble'])
   self.assertIn('immutable composition',p._system('planner'))
   self.assertEqual(rows,before)
   second=copy.deepcopy(rows[0]);second['trial_id']='second_blend'
   self.assertEqual(p._compact_payload({},[rows[0],second],[rows[0],second],9000,{})['parent_ids'],[])
 def test_ordinary_parents_remain_available(self):
  rows=[{'trial_id':'a','status':'ok','candidate':{'family':'lightgbm','params':{},'features':{}},'score':1.,'utility':-1.}]
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'FRANKEN_LLM_WIRE_POLICY':'baseline'},clear=True):
   p=Planner({'task_type':'regression','metric':'rmse'},pathlib.Path(d),time.monotonic()+10800,enabled=False,loop='adaptive')
   self.assertEqual(p._compact_payload({},rows,rows,9000,{})['parent_ids'],['a'])
if __name__=='__main__':unittest.main()
