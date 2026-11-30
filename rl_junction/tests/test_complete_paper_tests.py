import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from complete_paper_tests import merge_prefix


class Checks(unittest.TestCase):
    def test_completed_failure_is_preserved_and_only_missing_cases_added(self):
        cases=[dict(seed=i) for i in range(3)]
        failed=dict(case=cases[0],success=False,reason='excessive_tilt')
        new=[dict(case=c,success=True,reason='success') for c in cases[1:]]
        result=merge_prefix([failed],new,cases)
        self.assertEqual(len(result),3)
        self.assertIs(result[0],failed)
        self.assertFalse(result[0]['success'])

    def test_reordered_duplicate_and_partial_outcomes_are_rejected(self):
        cases=[dict(seed=i) for i in range(2)]
        first=dict(case=cases[0],reason='success')
        with self.assertRaises(ValueError):merge_prefix([first],[first],cases)
        with self.assertRaises(ValueError):merge_prefix([], [dict(case=cases[1],reason='success')],cases)
        with self.assertRaises(ValueError):merge_prefix([], [dict(case=cases[0],reason='running')],cases)


if __name__=='__main__':unittest.main()
