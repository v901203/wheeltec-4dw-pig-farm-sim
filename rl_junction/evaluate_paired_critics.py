#!/usr/bin/env python3
"""Compare critics on identical physical trajectories and assert actor equality."""
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from critic_diagnostics import discounted_returns, grouped_metrics, value_metrics
from evaluate_residual_validation import validation_cases
from fresh_critic import FreshCriticEnv
from phase_junction_bc import digest
from progress_io import write_json_atomic
from residual_scene import ExperimentScene
from train_residual_phase import validate_parent


def paired_rollout(env, before, after):
    obs, _ = env.reset()
    rows = []; actor_obs = []; critic_obs = []
    done = truncated = False
    while not (done or truncated):
        a = before.predict(obs, deterministic=True)[0]
        b = after.predict(obs, deterministic=True)[0]
        if not np.array_equal(a, b):
            raise RuntimeError('Paired critics have different deterministic actions')
        with torch.no_grad():
            values = [float(m.policy.predict_values(m.policy.obs_to_tensor(obs)[0]).item())
                      for m in (before, after)]
        actor_obs.append(obs['actor'].copy()); critic_obs.append(obs['critic'].copy())
        obs, reward, done, truncated, info = env.step(a)
        rows.append(dict(value_before=values[0], value_after=values[1], reward=float(reward),
                         action=np.asarray(a).tolist(), **info))
    return rows, np.asarray(actor_obs), np.asarray(critic_obs), done, truncated


def same_actor(before, after):
    def parameters(model):
        return {k:v for k,v in model.policy.state_dict().items()
                if k == 'log_std' or k.startswith(('mlp_extractor.policy_net.', 'action_net.'))}
    a, b = parameters(before), parameters(after)
    if not a or a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
        raise ValueError('Checkpoints do not contain identical actor weights')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc', type=Path, required=True)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--case-indices', type=int, nargs='+', default=[2,0])
    a = p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '47' or os.environ.get('IGN_PARTITION') != '4wd_env_47':
        p.error('Requires isolated domain 47 / partition 4wd_env_47')
    if not 1 <= a.repeats <= 10 or any(not 0 <= i < 8 for i in a.case_indices):
        p.error('Invalid bounded evaluation plan')
    metadata = [validate_parent(path, a.bc) for path in (a.before, a.after)]
    if any(m.get('critic_mode') != 'fresh' for m in metadata):
        p.error('This comparison requires matching fresh critic observation contracts')
    torch.set_num_threads(1)
    before = PPO.load(a.before, device='cpu'); after = PPO.load(a.after, device='cpu')
    same_actor(before, after)
    if before.gamma != after.gamma: raise ValueError('Different discount factors')
    a.output.mkdir(parents=True, exist_ok=False)
    state = dict(status='starting', complete=False, pid=os.getpid(), started=time.time(),
        before_sha256=digest(a.before), after_sha256=digest(a.after), bc_sha256=digest(a.bc),
        actor_weights_identical=True, trajectory_contract='Both critics evaluate each identical pre-action observation; only one shared actor moves the robot.',
        case_indices=a.case_indices, repeats=a.repeats, episodes=[],
        interpretation='Repeated fixed validation cases, no gradient updates and no final unseen test.')
    snapshot = a.output/'source_snapshot'; snapshot.mkdir()
    for name in ('evaluate_paired_critics.py','critic_diagnostics.py','fresh_critic.py',
                 'residual_phase_env.py','residual_scene.py','evaluate_residual_validation.py'):
        source = Path(__file__).parent/name; (snapshot/name).write_bytes(source.read_bytes())
    def save(): write_json_atomic(a.output/'evaluation.json', state)
    save()
    lock = open('/tmp/4wd_residual_training47.lock', 'w')
    writer = SummaryWriter(str(a.output/'tensorboard'))
    scene = ExperimentScene('logs/residual_phase/20261117')
    env = None; owned = False
    pooled = dict(target=[], before=[], after=[], task=[], phase=[], outcome=[])
    def stop(*_): raise InterruptedError('Evaluation interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); owned = True
        for repeat in range(a.repeats):
            simulation = scene.start('paired_critics_'+str(time.time_ns()), seed=12345)
            cases = [validation_cases()[i] for i in a.case_indices]
            state.update(status='running', repeat=repeat+1, simulation=simulation); save()
            env = FreshCriticEnv(a.bc, a.output/f'repeat_{repeat+1}/rollout', cases=cases, critic_mode='fresh')
            for index, case in zip(a.case_indices, cases):
                state['current_case'] = index; save()
                rows, actor_obs, critic_obs, done, truncated = paired_rollout(env, before, after)
                last = rows[-1]; outcome = 'success' if last['success'] else 'failure'
                target = discounted_returns([r['reward'] for r in rows], before.gamma) if done else np.full(len(rows), np.nan)
                values = {name:np.array([r['value_'+name] for r in rows]) for name in ('before','after')}
                row = dict(repeat=repeat+1, case=asdict(case), case_index=index,
                    success=last['success'], reason=last['reason'], final_stationary=last['final_stationary'],
                    steps=len(rows), truncated=truncated, motion_sim_seconds=.2*len(rows),
                    max_action_difference=0., critic={name:value_metrics(target, v) for name,v in values.items()} if done else {})
                row['trace'] = f'repeat_{repeat+1}_case_{index}.npz'
                np.savez_compressed(a.output/row['trace'], actor_observations=actor_obs,
                    critic_observations=critic_obs, rewards=[r['reward'] for r in rows],
                    returns=target, value_before=values['before'], value_after=values['after'],
                    actions=[r['action'] for r in rows], phases=[r['phase'] for r in rows],
                    terminated=done, truncated=truncated)
                state['episodes'].append(row)
                if done:
                    pooled['target'].extend(target); pooled['before'].extend(values['before']); pooled['after'].extend(values['after'])
                    pooled['task'].extend([case.task]*len(rows)); pooled['phase'].extend(r['phase'] for r in rows)
                    pooled['outcome'].extend([outcome]*len(rows))
                for name, metrics in row['critic'].items():
                    for metric, value in metrics.items():
                        if value is not None: writer.add_scalar(f'paired_validation/{name}/{metric}', value, len(state['episodes']))
                writer.add_scalar('paired_validation/success', float(last['success']), len(state['episodes']))
                writer.flush(); save(); print(json.dumps(row), flush=True)
            env.close(); env = None
        state['critic'] = {}
        for name in ('before','after'):
            groups = grouped_metrics(pooled['target'], pooled[name], pooled['task'], pooled['phase']) if pooled['target'] else {}
            for outcome in set(pooled['outcome']):
                mask = np.asarray(pooled['outcome']) == outcome
                groups['outcome/'+outcome] = value_metrics(np.asarray(pooled['target'])[mask], np.asarray(pooled[name])[mask])
            state['critic'][name] = groups
        state.update(status='complete', complete=True,
            success_count=sum(r['success'] for r in state['episodes']), total_cases=len(state['episodes']))
    except BaseException as exc:
        state.update(status='failed', error=str(exc)); raise
    finally:
        if env is not None: env.close()
        if owned:
            # Env.close() issues zero commands; leave our experiment server paused.
            import subprocess
            try:
                subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
                    '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
                    '--timeout','2000','--req','pause: true'], capture_output=True, timeout=5)
            except subprocess.TimeoutExpired: pass
        state['finished'] = time.time(); save()
        writer.flush(); writer.close(); lock.close()


if __name__ == '__main__': main()
