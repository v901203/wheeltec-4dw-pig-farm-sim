#!/usr/bin/env python3
"""Serial independent BC/PPO and 64/256-rollout experiments on domain 47."""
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene-root',type=Path,default=Path('logs/residual_phase/20261117'))
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires domain47 / partition4wd_env_47')
    from train_residual_phase import validate_parent
    from residual_scene import ExperimentScene
    from continue_residual_training import recoverable_error
    validate_parent(a.parent,a.bc)
    a.output.mkdir(parents=True,exist_ok=False);a.bc=a.bc.resolve();a.parent=a.parent.resolve()
    state=dict(pid=os.getpid(),status='waiting_for_existing_training',started_wall_time=time.time(),
        parent=str(a.parent),parent_sha256=digest(a.parent),bc_sha256=digest(a.bc),
        training_steps_per_arm=2048,training_seeds=[41,42,43],rollouts=[64,256],
        completed_stages=[],recoveries=[],case_set='same eight fixed validation cases; not an unseen test set',
        note='Same parent policy/value/optimizer and data budget; matched task/reset/policy seeds. WorldControl seed requested per fresh scene; bitwise physics/render reproducibility is not assumed.')
    path=a.output/'progress.json';stop=False
    def save():write_json_atomic(path,state)
    def request_stop(*_):
        nonlocal stop
        stop=True;state['stop_requested']=True;save()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    names=['run_critic_experiments.py','train_residual_diagnostics.py','evaluate_residual_comparison.py',
           'critic_diagnostics.py','residual_phase_env.py','residual_scene.py','train_residual_phase.py',
           'evaluate_residual_validation.py','report_critic_experiments.py','progress_io.py']
    state['sources']={name:digest(Path(__file__).parent/name) for name in names}
    for name in names:(snapshot/name).write_bytes((Path(__file__).parent/name).read_bytes())
    save();lock=open('/tmp/4wd_residual_training47.lock','w');owned=False
    manager=ExperimentScene(a.scene_root)
    def check_sources():
        if any(digest(Path(__file__).parent/name)!=h for name,h in state['sources'].items()):
            raise RuntimeError('Experiment sources changed while queued/running')
    def stage(name,script,arguments,simulation_seed):
        for attempt in range(2):
            if stop:raise InterruptedError('Stopped between stages')
            check_sources()
            folder=a.output/(name if not attempt else name+'_retry_1')
            variant=manager.start(f'critic_{name}_{time.time_ns()}',seed=simulation_seed)
            log=a.output/(folder.name+'.console.log')
            state.update(status='running',stage=name,stage_output=str(folder),simulation=variant);save()
            command=[sys.executable,'-u',str(Path(__file__).parent/script),*map(str,arguments),'--output',str(folder)]
            with log.open('w') as stream:
                child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                state.update(child_pid=child.pid,child_log=str(log));save()
                try:code=child.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    raise RuntimeError('Stage exceeded one-hour watchdog')
            if not code:
                state['completed_stages'].append(dict(name=name,output=str(folder)));save();return folder
            if attempt or len(state['recoveries'])>=3 or not recoverable_error(log.read_text()):
                raise RuntimeError(f'{name} failed; see {log}')
            state['recoveries'].append(dict(name=name,log=str(log),reason='transport failure; discard partial arm and restart with same parent/seed'));save()
        raise AssertionError('unreachable')
    try:
        while not stop:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);owned=True;break
            except BlockingIOError:time.sleep(5)
        if stop:raise InterruptedError('Stopped while waiting')
        baseline={}
        for mode in ('bc','ppo'):
            baseline[mode]=str(stage('baseline_'+mode,'evaluate_residual_comparison.py',
                ['--bc',a.bc,'--ppo',a.parent,'--mode',mode],12345)/'evaluation.json')
        state['baseline']=baseline;state['arms']=[];save()
        from report_critic_experiments import report
        report(a.output)
        for i,seed in enumerate((41,42,43)):
            # Counterbalance execution order; each pair uses the same start.
            for rollout in ((64,256) if i%2==0 else (256,64)):
                name=f'seed_{seed}_rollout_{rollout}'
                folder=stage(name,'train_residual_diagnostics.py',
                    ['--bc',a.bc,'--resume',a.parent,'--rollout',rollout,'--seed',seed,'--steps',2048],seed)
                evaluation=stage(name+'_validation','evaluate_residual_comparison.py',
                    ['--bc',a.bc,'--ppo',folder/'residual_ppo.zip','--mode','ppo'],12345)
                state['arms'].append(dict(seed=seed,rollout=rollout,training=str(folder/'training.json'),
                    evaluation=str(evaluation/'evaluation.json')));save()
                report(a.output)
        state['status']='complete'
    except InterruptedError as exc:state.update(status='stopped_between_stages',error=str(exc))
    except Exception as exc:state.update(status='failed',error=str(exc));raise
    finally:
        state['finished_wall_time']=time.time();save()
        from report_critic_experiments import report
        report(a.output)
        if owned:
            # Stop residual commands even if a killed child could not clean up.
            cleanup=['ign','service','-s','/world/pig_pen_16units_world/control',
                '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
                '--timeout','2000','--req','pause: true']
            try:subprocess.run(cleanup,capture_output=True,timeout=5)
            except subprocess.TimeoutExpired:pass
        lock.close()


if __name__=='__main__':main()
