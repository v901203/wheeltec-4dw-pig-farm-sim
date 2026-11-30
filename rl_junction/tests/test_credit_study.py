import copy
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from credit_study_metrics import ARMS, SEEDS, eligibility, sealed_cases, final_summary
from run_paper_abcd import plans
from phase_junction_bc import ROOT, digest
from complete_paper_tests import result_summary
from run_credit_study import training_args


def outcome(case, success=True, offset=.03):
    return dict(case=copy.deepcopy(case),success=success,reason='success' if success else 'time_limit',
        final_stationary=True,exit_offset_m=offset,motion_sim_seconds=25.,reward=35. if success else -5.,
        projection_fraction=.5,blocked_fraction=0.,fsm_correction_fraction=0.,inference_per_step_mean_ms=1.)


class Checks(unittest.TestCase):
    def setUp(self):
        self.train,self.val,self.oldtest=plans()

    def blocks(self):
        return [dict(arm=arm,repeat=rep,episodes=[outcome(c,offset=.029 if arm=='masked' else .03) for c in self.val])
                for arm in ARMS for rep in range(3)]

    def test_gate_requires48_and_rejects_regression_without_dropping_failure(self):
        blocks=self.blocks();self.assertTrue(eligibility(blocks,self.val)['passed'])
        with self.assertRaises(ValueError):eligibility(blocks[:-1],self.val)
        blocks[-1]['episodes'][0]['success']=False;blocks[-1]['episodes'][0]['reason']='time_limit'
        report=eligibility(blocks,self.val)
        self.assertFalse(report['passed']);self.assertEqual(report['summary']['masked']['episodes'],24)
        self.assertEqual(report['summary']['masked']['successes'],23)
        blocks=self.blocks();blocks[-1]['episodes'][0]['final_stationary']=False
        self.assertFalse(eligibility(blocks,self.val)['passed'])
        blocks=self.blocks()
        for b in blocks:
            if b['arm']=='masked':
                for row in b['episodes']:row['exit_offset_m']=.04
        self.assertFalse(eligibility(blocks,self.val)['checks']['offset_noninferior'])

    def test_disjoint_cases_and_strict_statistics(self):
        cases=sealed_cases(self.train,self.val,self.oldtest);self.assertEqual(len(cases),16)
        blocks=[dict(arm=arm,seed=seed,episodes=[outcome(c) for c in cases]) for arm in ARMS for seed in SEEDS]
        report=final_summary(blocks);self.assertEqual(report['masked']['metrics']['success_rate']['mean'],1.)
        bad=copy.deepcopy(blocks);bad[-1]['episodes'][0]['case']['seed']+=1
        with self.assertRaises(ValueError):final_summary(bad)
        bad=self.blocks();bad[-1]['episodes'][0]['exit_offset_m']=float('nan')
        with self.assertRaises(ValueError):eligibility(bad,self.val)

    def test_training_arms_keep_equal_budget_and_disable_new_reward(self):
        script,a=training_args('original','anchor','bc','parent',11,'cases',2048)
        self.assertEqual(script,'paper_abcd_train.py');self.assertEqual(a[a.index('--steps')+1],'2048')
        script,b=training_args('masked','anchor','bc','parent',11,'cases',2048)
        self.assertEqual(script,'train_actor_credit.py');self.assertIn('--mask-only',b)
        self.assertIn('--controlled-study',b);self.assertNotIn('--experimental-exit-objective',b)

    def run_driver(self, output, fail_gate=False, partial_failure=False):
        import run_credit_study as driver
        nominal=json.loads((ROOT/'logs/residual_phase/20261125/c_critic_continuation_01/progress.json').read_text())['simulation']
        calls=[];evaluations=[];partial_done=False
        class Scene:
            def __init__(self,*_):
                self.state=output.parent/'fake_server.json';self.state.write_text('{}')
            def start(self,*_,**__):return nominal
        class Process:
            pid=987654321
            def __init__(self,args,**kwargs):
                nonlocal partial_done
                self.code=0
                if any('watch_paper_convergence.py' in str(x) for x in args):return
                args=list(map(str,args));folder=Path(args[args.index('--output')+1]);folder.mkdir(parents=True)
                def arg(k):return args[args.index(k)+1]
                if any('paper_abcd_evaluate.py' in x for x in args):
                    cases=json.loads(Path(arg('--cases')).read_text());cp=Path(arg('--ppo'));bc=Path(arg('--bc'))
                    key=str(folder);evaluations.append(key)
                    if cases[0]['split']=='test':
                        assert (output/'frozen_selection.json').exists()
                        assert len(calls)==18
                    rows=[outcome(c,success=not(fail_gate and 'recheck' in key and 'masked' in key)) for c in cases]
                    if partial_failure and not partial_done and 'recheck_0_original' in key:
                        partial_done=True;rows=rows[:2];rows[0]['success']=False;rows[0]['reason']='time_limit'
                        self.code=1;kwargs['stdout'].write('Gazebo service timed out: fake infrastructure failure\n');kwargs['stdout'].flush()
                    data=dict(complete=not self.code,episodes=rows,bc_sha256=digest(bc),ppo_sha256=digest(cp),
                        steps=json.loads(cp.with_name('training.json').read_text())['steps'],summary=result_summary(rows))
                    (folder/'evaluation.json').write_text(json.dumps(data))
                else:
                    parent=Path(arg('--resume') if '--resume' in args else arg('--parent'))
                    meta=json.loads(parent.with_name('training.json').read_text())
                    target=meta['steps']+int(arg('--steps'));end=folder/'final';end.mkdir()
                    cp=end/'residual_ppo.zip';cp.write_bytes(str(folder).encode())
                    meta.update(steps=target,model_sha256=digest(cp),case_cursor=meta['case_cursor']+16,complete=True)
                    (end/'training.json').write_text(json.dumps(meta));calls.append((args,target))
            def poll(self):return self.code
            def wait(self,timeout=None):return self.code
            def terminate(self):self.code=-15
        with patch.object(sys,'argv',['run_credit_study.py','--output',str(output)]),\
                patch.dict('os.environ',{'ROS_DOMAIN_ID':'47','IGN_PARTITION':'4wd_env_47'}),\
                patch.object(driver,'ExperimentScene',Scene),patch.object(driver.subprocess,'Popen',Process),\
                patch.object(driver.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
            driver.main()
        return calls,evaluations,json.loads((output/'results.json').read_text())

    def test_complete_orchestration_freezes_selection_before96_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls,evals,result=self.run_driver(Path(tmp)/'study',partial_failure=True)
            self.assertEqual(result['status'],'complete');self.assertTrue(result['gate']['passed'])
            self.assertEqual(result['completed_recheck_cases'],48);self.assertEqual(len(calls),18)
            self.assertEqual(result['completed_paired_training_steps'],36864)
            self.assertEqual(result['completed_test_cases'],96)
            self.assertEqual(len(result['recoveries']),1)
            retained=result['recheck'][0]['episodes'][0]
            self.assertFalse(retained['success']);self.assertEqual(retained['reason'],'time_limit')
            self.assertTrue(result['formal_test_opened'])
            self.assertEqual(len(result['selected']),6)

    def test_failed_gate_starts_no_training_or_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls,evals,result=self.run_driver(Path(tmp)/'study',fail_gate=True)
            self.assertEqual(len(calls),0);self.assertEqual(result['completed_recheck_cases'],48)
            self.assertFalse(result['training_started']);self.assertFalse(result['formal_test_opened'])
            self.assertEqual(result['phase'],'stopped_after_recheck')


if __name__=='__main__':unittest.main()
