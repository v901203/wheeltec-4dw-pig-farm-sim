import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from watch_paper_convergence import read_complete_lines,Series


class Checks(unittest.TestCase):
    def test_partial_json_line_is_not_consumed_or_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'trace';p.write_bytes(b'{"step":1}\n{"step":')
            rows,offset=read_complete_lines(p,0)
            self.assertEqual(rows,[{'step':1}])
            with p.open('ab') as f:f.write(b'2}\n')
            rows,offset2=read_complete_lines(p,offset)
            self.assertEqual(rows,[{'step':2}])
            self.assertEqual(read_complete_lines(p,offset2),([],offset2))

    def test_real_step_window_and_only_complete_episode_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);series=Series(p);totals={}
            try:
                for step in range(1,65):
                    row=dict(episode=1 if step<=40 else 2,case={'task':'RIGHT_ENTER'},
                        phase='CENTER',reward_components={'progress':.1},projection=False,blocked=False,
                        success=step==40,reason='success' if step==40 else 'running')
                    series.transition(row,step,totals)
                self.assertEqual(series.count,1)
                rows=list(csv.DictReader((p/'episode_metrics.csv').open()))
                self.assertEqual(len(rows),1);self.assertAlmostEqual(float(rows[0]['return']),4.)
                rows=list(csv.DictReader((p/'step_metrics.csv').open()))
                self.assertEqual([int(r['step']) for r in rows],[32,64])
                self.assertAlmostEqual(float(rows[-1]['reward_mean']),.1)
                self.assertIn(2,totals)
            finally:series.close()
            events=EventAccumulator(str(p/'tensorboard'));events.Reload()
            self.assertEqual(len(events.Scalars('episodes/return')),1)
            self.assertEqual(len(events.Scalars('dense_steps/reward_mean')),2)


if __name__=='__main__':unittest.main()
