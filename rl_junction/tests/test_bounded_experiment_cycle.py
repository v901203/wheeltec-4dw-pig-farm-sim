import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_bounded_experiment_cycle import ACTIONS,Cycle,GATE,LIMITS,ROOT,allowed_actions,checked_rows,compare,digest,repeatability,training_command

CASES=[dict(seed=1,task='RIGHT_RETURN'),dict(seed=2,task='LEFT_ENTER')]
def ep(case,offset=.03):
 return dict(case=case,success=True,final_stationary=True,reason='success',exit_offset_m=offset,
             motion_sim_seconds=20.,reward=30.,fsm_correction_fraction=0.,blocked_fraction=0.)

class NullWriter:
 def __init__(self,*a,**k):pass
 def add_scalar(self,*a,**k):pass
 def flush(self):pass
 def close(self):pass

class Tests(unittest.TestCase):
 def test_no_training_until_independent_gate(self):
  self.assertEqual(allowed_actions({}),['stop','diagnostic_retest'])
  self.assertIn('continue_ppo',allowed_actions({'repeatability':{'passed':True}}))
  self.assertNotIn('enable_credit_mask',allowed_actions({'repeatability':{'passed':True},'mask_enabled':True}))
  self.assertEqual(allowed_actions({'must_stop':'unstable','repeatability':{'passed':True}}),['stop'])
 def test_repeatability_rejects_noise_failure_and_insufficient_count(self):
  blocks=[dict(episodes=[ep(c) for c in CASES]) for i in range(3)]
  self.assertTrue(repeatability(blocks,CASES)['passed'])
  self.assertFalse(repeatability(blocks[:2],CASES)['passed'])
  blocks[2]['episodes'][0]['exit_offset_m']=.09
  self.assertFalse(repeatability(blocks,CASES)['passed'])
 def test_comparison_requires_real_improvement_and_task_nonregression(self):
  ref=[ep(c) for c in CASES];better=[ep(c,.025) for c in CASES]
  self.assertTrue(compare(ref,better,CASES)['passed'])
  self.assertFalse(compare(ref,ref,CASES)['passed'])
  better[1]['final_stationary']=False
  self.assertFalse(compare(ref,better,CASES)['passed'])
  better=[ep(CASES[0],.001),ep(CASES[1],.04)]
  self.assertFalse(compare(ref,better,CASES)['passed'])
 def test_incomplete_nan_or_misaligned_validation(self):
  with self.assertRaises(ValueError):checked_rows([ep(CASES[1]),ep(CASES[0])],CASES)
  e=ep(CASES[0]);e['reward']=float('nan')
  with self.assertRaises(ValueError):checked_rows([e,ep(CASES[1])],CASES)
 def test_fixed_training_budget_and_argv_only(self):
  plan=dict(anchor='a',bc='b',training_cases='c')
  for action in ('continue_ppo','enable_credit_mask'):
   cmd=training_command(action,plan,Path('parent'),Path('output'))
   self.assertEqual(cmd[cmd.index('--steps')+1],'2048')
   self.assertNotIn('--experimental-exit-objective',cmd)
  with self.assertRaises(ValueError):training_command('rm -rf',plan,Path('p'),Path('o'))
 def integration(self,bad_candidate=False,diagnostic_first=False):
  tmp=tempfile.TemporaryDirectory(dir=ROOT/'logs');self.addCleanup(tmp.cleanup);root=Path(tmp.name)
  parent=root/'parent.zip';parent.write_bytes(b'old');meta=dict(complete=True,checkpoint_kind='optimizer_boundary',steps=8192,model_sha256=digest(parent))
  (root/'training.json').write_text(json.dumps(meta));source=root/'initial';source.mkdir()
  blocks=[dict(arm='baseline',episodes=[ep(c) for c in CASES]) for i in range(3)]
  (source/'results.json').write_text(json.dumps(dict(blocks=blocks)))
  plan=dict(parent=str(parent),initial_run=str(source),diagnostic_cases=CASES,validation_cases=CASES,
            anchor='a',bc='b',training_cases='c',pins={},world_sha256='fixed')
  class FakeCycle(Cycle):
   def ai(self,index):
    if diagnostic_first:action='diagnostic_retest' if index==1 else 'enable_credit_mask'
    else:action='stop' if self.state.get('must_stop') or index==2 else 'continue_ppo'
    return dict(action=action,reason_zh='test',hypothesis_zh='test',evidence_files=[])
   def start_scene(self,name):return None
   def evaluate(self,name,cases,checkpoint):
    is_candidate='candidate' in name
    return dict(episodes=[ep(c,.05 if bad_candidate and is_candidate else .02 if is_candidate else .03) for c in cases])
   def run_worker(self,command,folder,server=None):
    self.assert_train_cmd=command
    final=folder/'final';final.mkdir(parents=True);checkpoint=final/'residual_ppo.zip';checkpoint.write_bytes(b'new')
    (final/'training.json').write_text(json.dumps(dict(meta,steps=10240,model_sha256=digest(checkpoint))))
    (folder/'critic.jsonl').write_text('{}\n');m=folder/'metrics';m.mkdir()
    for name in ('progress.csv','progress.json','events.out.tfevents.fake'):(m/name).write_text('')
  cycle=FakeCycle(plan,root/'cycle')
  with patch.dict(sys.modules,{'torch.utils.tensorboard':SimpleNamespace(SummaryWriter=NullWriter)}):cycle.run()
  return cycle,parent
 def test_full_loop_train_validate_then_stop(self):
  c,parent=self.integration()
  self.assertEqual(c.state['status'],'complete');self.assertEqual(c.state['training_steps'],2048)
  self.assertNotEqual(c.state['latest'],str(parent));self.assertEqual(parent.read_bytes(),b'old')
  self.assertEqual(len(c.state['rounds']),2)
 def test_diagnostic_then_single_model_change(self):
  c,parent=self.integration(diagnostic_first=True)
  self.assertEqual(c.state['rounds'][0]['decision']['action'],'diagnostic_retest')
  self.assertTrue(c.state['repeatability']['passed'])
  self.assertEqual(c.state['training_steps'],2048)
  self.assertTrue(c.state['mask_enabled'])
  self.assertIn('--mask-only',c.assert_train_cmd)
  self.assertEqual(len(c.state['rounds']),2)
 def test_regression_is_retained_but_not_promoted(self):
  c,parent=self.integration(bad_candidate=True)
  self.assertEqual(c.state['latest'],str(parent));self.assertTrue(c.state['must_stop'])
  self.assertEqual(c.state['rounds'][1]['decision']['action'],'stop')
  self.assertTrue((c.out/'round_1_train/final/residual_ppo.zip').exists())

if __name__=='__main__':unittest.main()
