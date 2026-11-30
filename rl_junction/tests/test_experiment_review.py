import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_review import audit, publish, watch


def episode(seed=1,success=True):
    return dict(case=dict(seed=seed,task='RIGHT_RETURN'),success=success,
                reason='success' if success else 'time_limit',final_stationary=True,
                exit_offset_m=.03,motion_sim_seconds=20.,reward=10.,blocked_fraction=0.)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
    def write(self,name,data):
        (self.root/name).write_text(json.dumps(data))
    def complete(self,episodes):
        self.write('progress.json',dict(status='complete',total_episodes=len(episodes)))
        self.write('results.json',dict(blocks=[dict(arm='baseline',repeat=0,episodes=episodes)]))
    def test_preserves_failures_without_biasing_success_offset(self):
        e=episode(2,False);e['exit_offset_m']=.14
        self.complete([episode(),e]);r,_=audit(self.root)
        self.assertEqual(r['decision'],'diagnose_before_continue')
        v=r['summaries']['baseline'];self.assertEqual(v['success_rate'],.5)
        self.assertEqual(v['metrics']['exit_offset_m']['mean'],.03)
        self.assertEqual(v['metrics']['exit_offset_m']['n'],1)
    def test_incomplete_duplicate_and_nan_rejected(self):
        self.complete([episode(),episode()]);r,_=audit(self.root)
        self.assertEqual(r['decision'],'repair_or_recover')
        e=episode();e['exit_offset_m']=float('nan');self.complete([e])
        self.assertEqual(audit(self.root)[0]['decision'],'repair_or_recover')
        self.write('progress.json',dict(status='complete',total_episodes=9))
        self.assertTrue(any('Expected 9' in s for s in audit(self.root)[0]['issues']))
    def test_failed_gate_never_launches_followup(self):
        self.complete([episode()]);self.write('eligibility.json',dict(passed=False))
        with patch('subprocess.Popen',side_effect=AssertionError('No subprocess should launch')):
            r=publish(self.root,self.root/'review')
        self.assertEqual(r['decision'],'stop_declared_gate')
        self.assertFalse(r['auto_training_started'])
    def test_stop_and_input_integrity_failures(self):
        e=episode();e['final_stationary']=False;self.complete([e])
        self.assertEqual(audit(self.root)[0]['decision'],'repair_or_recover')
        self.complete([episode()]);self.write('protocol.json',dict(pins={'missing.pt':'bad'}))
        self.assertEqual(audit(self.root)[0]['decision'],'repair_or_recover')
    def test_orphaned_and_failed_jobs(self):
        self.write('progress.json',dict(status='running',pid=999999999))
        self.assertEqual(audit(self.root)[0]['decision'],'repair_or_recover')
        self.write('progress.json',dict(status='failed',error='Transport unavailable'))
        self.assertEqual(audit(self.root)[0]['decision'],'repair_or_recover')
    def test_wait_and_bounded_watch(self):
        self.write('progress.json',dict(status='running'))
        self.assertEqual(audit(self.root)[0]['decision'],'wait')
        r=watch(self.root,self.root/'review',max_seconds=.01,poll=.005)
        self.assertEqual(r['decision'],'watch_timeout')
    def test_foreground_wrapper_reaches_postrun_review(self):
        import subprocess
        script=Path(__file__).resolve().parents[1]/'experiment_review.py'
        command=[sys.executable,str(script),'run','--run',str(self.root),'--max-hours','0.01','--',
                 sys.executable,'-c',"import json,pathlib; pathlib.Path("+repr(str(self.root/'progress.json'))+").write_text(json.dumps({'status':'complete'}))"]
        subprocess.run(command,check=True,capture_output=True,text=True)
        result=json.loads((self.root/'postrun_review/review.json').read_text())
        self.assertEqual(result['decision'],'validate_checkpoint')

    def test_watcher_does_not_create_worker_output_before_start(self):
        run=self.root/'fresh_worker';out=run/'postrun_review'
        def worker_starts(seconds):
            self.assertFalse(run.exists())
            run.mkdir();(run/'progress.json').write_text(json.dumps({'status':'complete'}))
        with patch('experiment_review.time.sleep',side_effect=worker_starts):
            r=watch(run,out,max_seconds=1,poll=.01)
        self.assertEqual(r['decision'],'validate_checkpoint')
        self.assertTrue((out/'review.json').exists())

    def test_training_completion_requires_validation(self):
        self.write('progress.json',dict(status='complete'))
        self.assertEqual(audit(self.root)[0]['decision'],'validate_checkpoint')

if __name__=='__main__':unittest.main()
