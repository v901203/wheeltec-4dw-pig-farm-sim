import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate_critic import CalibratedValue, split_episodes, load_episodes
from export_calibrated_critic import apply_calibration
from stable_baselines3 import PPO
from test_residual_resume import TinyEnv
import tempfile
import json


class Checks(unittest.TestCase):
    def test_returns_use_terminal_rewards_and_exclude_partial_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'rollout').mkdir(); (root/'critic_arrays').mkdir()
            rows=[]
            for episode,step,reason,reward,success in ((1,1,'running',1.,False),(1,2,'failed',-10.,False),(2,1,'running',2.,False)):
                rows.append(dict(episode=episode,step=step,reason=reason,success=success,
                    case=dict(task='RIGHT_ENTER'),phase='CENTER',reward_components=dict(terminal=reward)))
            (root/'rollout/transitions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            np.savez(root/'critic_arrays/update_000003.npz',observations_critic=np.zeros((3,8)),phases=np.array(['CENTER']*3))
            episodes=load_episodes(root,.5)
            self.assertEqual(len(episodes),1); self.assertTrue(episodes[0]['failure'])
            np.testing.assert_array_equal(episodes[0]['y'],[-4.,-10.])
            rows[0]['phase']='TURN'
            (root/'rollout/transitions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):load_episodes(root,.5)

    def test_split_keeps_whole_episodes_and_all_tasks(self):
        episodes = [dict(id=i, task=str(i % 4)) for i in range(12)]
        train, val = split_episodes(episodes)
        self.assertEqual({e['id'] for e in val}, {4,5,6,7})
        self.assertFalse({e['id'] for e in train} & {e['id'] for e in val})
        with self.assertRaises(ValueError): split_episodes(episodes[:7])

    def test_export_preserves_actor_and_actor_moments_and_physical_values(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bc=root/'bc'; bc.write_bytes(b'fixed')
            m=PPO('MlpPolicy', TinyEnv(bc,root), n_steps=64, batch_size=32,
                n_epochs=1, policy_kwargs=dict(net_arch=[16]))
            m.learn(64)
            actor_params=list(m.policy.mlp_extractor.policy_net.parameters())+list(m.policy.action_net.parameters())+[m.policy.log_std]
            old_moments={p:copy.deepcopy(m.policy.optimizer.state[p]) for p in actor_params}
            x=torch.rand(10,8); before=m.predict(x.numpy(),deterministic=True)[0]
            c=CalibratedValue(m.policy.mlp_extractor.value_net,m.policy.value_net,
                np.zeros(8),np.ones(8),14.,4.)
            with torch.no_grad(): c.head.weight.mul_(.5)
            apply_calibration(m,dict(variant='raw_continued',state_dict=c.state_dict()))
            np.testing.assert_array_equal(before,m.predict(x.numpy(),deterministic=True)[0])
            with torch.no_grad(): torch.testing.assert_close(c(x),m.policy.predict_values(x).flatten())
            for p, values in old_moments.items():
                for name,v in values.items():torch.testing.assert_close(v,m.policy.optimizer.state[p][name],rtol=0,atol=0)
            for p in m.policy.value_net.parameters(): self.assertNotIn(p,m.policy.optimizer.state)


if __name__ == '__main__':unittest.main()
