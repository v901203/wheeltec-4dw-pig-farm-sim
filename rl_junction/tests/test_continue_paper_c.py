import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from continue_paper_c import boundary
from phase_junction_bc import digest


class Checks(unittest.TestCase):
    def test_recovery_uses_intact_update_boundary_below_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def saved(folder, steps):
                folder.mkdir(parents=True)
                cp = folder/'residual_ppo.zip'; cp.write_bytes(str(steps).encode())
                (folder/'training.json').write_text(json.dumps(dict(steps=steps, model_sha256=digest(cp))))
                return cp
            parent = saved(root/'parent', 6144)
            stage = root/'stage'
            expected = saved(stage/'checkpoints/step_006912', 6912)
            saved(stage/'final', 8192)
            self.assertEqual(boundary(stage, parent, 7168), (6912, expected))
            self.assertEqual(boundary(stage, parent, 8192)[0], 8192)
            expected.write_bytes(b'corrupt')
            self.assertEqual(boundary(stage, parent, 8192)[0], 8192)
            self.assertEqual(boundary(stage, parent, 7168), (6144, parent))


if __name__ == '__main__':
    unittest.main()
