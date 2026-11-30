import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from replicate_critic_continuation import summarize


class Checks(unittest.TestCase):
    def test_three_seed_summary_is_paired_by_seed_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runs=[]
            for seed in (45,46,47):
                folder=root/str(seed);folder.mkdir();runs.append(folder)
                arms={}
                for name,offset in (('original',.02),('calibrated',.01)):
                    arms[name]=dict(summary=dict(success=1.,exit_offset_m=offset,motion_sim_seconds=26.,
                        fsm_fraction=0.,blocked_fraction=0.,projection_fraction=.6),
                        critic={'global':dict(mse=2.,bias=0.,explained_variance=.5)})
                (folder/'comparison.json').write_text(json.dumps(dict(complete=True,seed=seed,steps_per_arm=2048,arms=arms)))
            r=summarize(runs,root)
            self.assertTrue(r['complete']);self.assertEqual(r['seeds'],[45,46,47])
            self.assertAlmostEqual(r['paired_differences']['exit_offset_m']['mean'],-.01)
            self.assertEqual(r['paired_differences']['exit_offset_m']['sample_std'],0.)
            self.assertFalse(summarize(runs[:1],root)['complete'])
            with self.assertRaises(ValueError):summarize([runs[0],runs[0]],root)


if __name__=='__main__':unittest.main()
