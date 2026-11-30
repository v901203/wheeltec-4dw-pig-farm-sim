import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wake_experiment_ai import wake
ROOT=Path(__file__).resolve().parents[2]


class WakeTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'logs');self.addCleanup(self.tmp.cleanup)
  self.run=Path(self.tmp.name);self.output=self.run/'ai_review'
  self.fake=self.run/'fake_codex'
  payload=dict(status='analyzed',summary_zh='測試',decision='targeted_retest',findings=[],uncertainties=[],evidence_files=[],next_action_zh='固定案例重測',may_execute_automatically=False)
  self.fake.write_text('#!/usr/bin/env python3\nimport json,sys,pathlib\nassert sys.argv[sys.argv.index("--sandbox")+1]=="read-only"\nassert "--dangerously-bypass-approvals-and-sandbox" not in sys.argv\nsys.stdin.buffer.read()\npathlib.Path(sys.argv[sys.argv.index("-o")+1]).write_text('+repr(json.dumps(payload))+')\n')
  self.fake.chmod(0o755)
 def test_terminal_event_wakes_once(self):
  with patch('wake_experiment_ai.watch',return_value={'decision':'diagnose_before_continue'}):
   a=wake(self.run,self.output,str(self.fake));self.assertEqual(a['status'],'complete')
  self.fake.unlink()
  with patch('wake_experiment_ai.watch',side_effect=AssertionError('must not re-run')):
   b=wake(self.run,self.output,str(self.fake));self.assertEqual(b['status'],'complete')
  self.assertTrue((self.output/'analysis.txt').exists())
 def test_no_wake_on_watch_timeout(self):
  with patch('wake_experiment_ai.watch',return_value={'decision':'watch_timeout'}),patch('wake_experiment_ai.subprocess.Popen',side_effect=AssertionError('must not launch')):
   a=wake(self.run,self.output,str(self.fake));self.assertEqual(a['status'],'watch_timeout')
 def test_failed_invocation_not_retried(self):
  self.fake.write_text('#!/usr/bin/env python3\nraise SystemExit(7)\n')
  with patch('wake_experiment_ai.watch',return_value={'decision':'repair_or_recover'}):
   with self.assertRaises(RuntimeError):wake(self.run,self.output,str(self.fake))
  with patch('wake_experiment_ai.watch',side_effect=AssertionError('must not retry')):
   self.assertEqual(wake(self.run,self.output,str(self.fake))['status'],'failed')

if __name__=='__main__':unittest.main()
