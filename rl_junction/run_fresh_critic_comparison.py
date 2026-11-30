#!/usr/bin/env python3
"""Bounded pilot: one matched seed, cached/fresh critic, eight-case validation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from phase_junction_bc import digest
from progress_io import write_json_atomic


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--calibrated-parent', type=Path,
                   help='Compare original/calibrated fresh critics instead of cached/fresh observations')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=44)
    p.add_argument('--steps', type=int, default=2048)
    a = p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '47' or os.environ.get('IGN_PARTITION') != '4wd_env_47':
        p.error('Requires isolated domain 47 / partition 4wd_env_47')
    if a.steps < 256 or a.steps % 256:
        p.error('Steps must be a positive multiple of 256')
    from residual_scene import ExperimentScene
    from train_residual_phase import validate_parent
    validate_parent(a.parent, a.bc)
    if a.calibrated_parent:
        from stable_baselines3 import PPO
        from evaluate_paired_critics import same_actor
        import torch
        torch.set_num_threads(1)
        first=validate_parent(a.parent,a.bc);second=validate_parent(a.calibrated_parent,a.bc)
        if first['steps']!=second['steps'] or any(m.get('critic_mode')!='fresh' for m in (first,second)):
            raise ValueError('Matched calibrated comparison requires equal steps and fresh critic inputs')
        models=[PPO.load(path,device='cpu') for path in (a.parent,a.calibrated_parent)]
        same_actor(*models)
        for name,param in models[0].policy.named_parameters():
            if name=='log_std' or name.startswith(('mlp_extractor.policy_net.','action_net.')):
                other=dict(models[1].policy.named_parameters())[name]
                left=models[0].policy.optimizer.state.get(param,{})
                right=models[1].policy.optimizer.state.get(other,{})
                if left.keys()!=right.keys() or any(not torch.equal(left[k],right[k]) for k in left):
                    raise ValueError('Actor optimizer moments differ: '+name)
        a.calibrated_parent=a.calibrated_parent.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    a.bc = a.bc.resolve(); a.parent = a.parent.resolve()
    state = dict(pid=os.getpid(), status='waiting_for_lock', seed=a.seed,
                 steps_per_arm=a.steps, parent=str(a.parent), parent_sha256=digest(a.parent),
                 bc_sha256=digest(a.bc), started_wall_time=time.time(), completed_stages=[],
                 note='One-seed pilot, fixed eight validation cases; no convergence/generalization claim.')
    if a.calibrated_parent:
        state.update(comparison='Original/calibrated critic weights; same actor and actor optimizer; critic moments reset in BOTH arms',
            calibrated_parent=str(a.calibrated_parent),calibrated_parent_sha256=digest(a.calibrated_parent),
            safety='Original controller and guards; bounded alignment disabled',
            starting_steps=first['steps'],
            report_requires='Task outcomes and critic metrics by outcome; cross-trajectory value errors are not a paired critic test')
    progress = a.output/'progress.json'
    def save(): write_json_atomic(progress, state)
    child = None; stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    names = ('run_fresh_critic_comparison.py', 'fresh_critic.py', 'train_fresh_critic.py',
             'train_residual_diagnostics.py', 'evaluate_residual_comparison.py',
             'critic_diagnostics.py', 'residual_phase_env.py', 'residual_scene.py',
             'train_residual_phase.py', 'evaluate_residual_validation.py', 'progress_io.py')
    names=names+('evaluate_paired_critics.py',)
    snapshot = a.output/'source_snapshot'; snapshot.mkdir()
    state['sources'] = {}
    for name in names:
        source = Path(__file__).parent/name
        (snapshot/name).write_bytes(source.read_bytes()); state['sources'][name] = digest(source)
    save()
    scene = ExperimentScene('logs/residual_phase/20261117')
    lock = open('/tmp/4wd_residual_training47.lock', 'w'); owned = False
    def stage(name, script, arguments, seed):
        nonlocal child
        if stopping: raise InterruptedError('Stop requested')
        for source, expected in state['sources'].items():
            if digest(Path(__file__).parent/source) != expected:
                raise RuntimeError('Experiment source changed: '+source)
        simulation = scene.start('fresh_'+name+'_'+str(time.time_ns()), seed=seed)
        folder = a.output/name
        state.update(status='running', stage=name, stage_output=str(folder), simulation=simulation); save()
        with (a.output/(name+'.console.log')).open('w') as stream:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).parent/script),
                *map(str, arguments), '--output', str(folder)], stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid; save()
            try:
                code = child.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                child.terminate()
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
                raise RuntimeError('One-hour stage watchdog expired')
        if stopping: raise InterruptedError('Stop requested')
        if code: raise RuntimeError(name+' failed; inspect console log')
        state['completed_stages'].append(name); save()
        return folder
    try:
        while not stopping:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); owned = True; break
            except BlockingIOError: time.sleep(1)
        if stopping: raise InterruptedError('Stop requested')
        arms=[('original','fresh',a.parent),('calibrated','fresh',a.calibrated_parent)] if a.calibrated_parent else [
            ('cached','cached',a.parent),('fresh','fresh',a.parent)]
        for name,mode,parent in arms:
            args=['--bc',a.bc,'--resume',parent,'--critic-mode',mode,'--seed',a.seed,'--steps',a.steps]
            if a.calibrated_parent:args.append('--reset-critic-optimizer')
            folder = stage(name, 'train_fresh_critic.py',args, a.seed)
            stage(name+'_validation', 'evaluate_residual_comparison.py',
                ['--bc', a.bc, '--ppo', folder/'residual_ppo.zip', '--mode', 'ppo'], 12345)
        state['status'] = 'complete'
        if a.calibrated_parent:
            results={name:json.loads((a.output/(name+'_validation')/'evaluation.json').read_text())
                     for name in ('original','calibrated')}
            summary=dict(complete=True,seed=a.seed,steps_per_arm=a.steps,arms={name:dict(
                summary=r['summary'],critic=r['critic'],checkpoint=str(a.output/name/'residual_ppo.zip'))
                for name,r in results.items()},production_model_changed=False,
                interpretation='One-seed pilot; task-matched on-policy evaluation, not a paired critic-only comparison or proof of convergence.')
            write_json_atomic(a.output/'comparison.json',summary)
    except InterruptedError as exc:
        state.update(status='stopped', error=str(exc))
    except Exception as exc:
        state.update(status='failed', error=str(exc)); raise
    finally:
        state['finished_wall_time'] = time.time(); save()
        if owned:
            try:
                subprocess.run(['ign', 'service', '-s', '/world/pig_pen_16units_world/control',
                    '--reqtype', 'ignition.msgs.WorldControl', '--reptype', 'ignition.msgs.Boolean',
                    '--timeout', '2000', '--req', 'pause: true'], capture_output=True, timeout=5)
            except subprocess.TimeoutExpired: pass
        lock.close()


if __name__ == '__main__':
    main()
