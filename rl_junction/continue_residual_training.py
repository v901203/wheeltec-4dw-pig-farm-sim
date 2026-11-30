#!/usr/bin/env python3
"""Bounded unattended serial training/validation, retaining every completed chunk."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def recoverable_error(text):
    return any(reason in text for reason in (
        'Gazebo service timed out:', 'Missing Gazebo service bridge:',
        'No synchronized fresh scan/odom/ground_truth after stepping;',
        'World advanced beyond requested steps;'))


def recovery_checkpoint(folder, bc, parent, target):
    from train_residual_phase import validate_parent
    best=Path(parent)
    last=validate_parent(best,bc)['steps']
    for path in Path(folder).glob('checkpoints/step_*/residual_ppo.zip'):
        try:value=validate_parent(path,bc)
        except (OSError,ValueError,KeyError):continue
        if last<value['steps']<target:
            best,last=path.resolve(),value['steps']
    return best,last


def plateau(history):
    """A small fixed validation plateau is a candidate, never convergence proof."""
    if len(history)<5:return False
    recent=[v['summary'] for v in history[-5:]]
    return (all(v['success_rate']>=.9 and v['final_stationary_rate']==1 and v['blocked_fraction']==0 for v in recent)
            and max(v['mean_exit_offset_m'] for v in recent)-min(v['mean_exit_offset_m'] for v in recent)<.01
            and max(v['fsm_fraction'] for v in recent)-min(v['fsm_fraction'] for v in recent)<.02)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--hours',type=float,default=4)
    p.add_argument('--max-additional-steps',type=int,default=16384)
    p.add_argument('--scene-root',type=Path,default=Path('logs/residual_phase/20261117'))
    p.add_argument('--skip-baseline',action='store_true',help='Begin training immediately; validate after chunks')
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain 47 / partition 4wd_env_47')
    if not 0<a.hours<=24 or a.max_additional_steps<1024 or a.max_additional_steps%1024:
        p.error('hours must be (0,24]; steps a positive multiple of 1024')
    import fcntl
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False)
    current=a.resume.resolve();bc=a.bc.resolve()
    initial=json.loads(current.with_name('training.json').read_text())['steps']
    state=dict(pid=os.getpid(),started_wall_time=time.time(),budget_hours=a.hours,
               initial_steps=initial,additional_steps=0,latest_checkpoint=str(current),
               best_checkpoint=None,validation=[],recoveries=[],status='running',phase='baseline_validation',
               note='Soft time budget checked between chunks. Current chunk/validation finishes safely; plateau is not proof of convergence.')
    path=a.output/'progress.json';child=None;stop=False
    def save():path.write_text(json.dumps(state,indent=2)+'\n')
    def stop_request(*_):
        nonlocal stop
        stop=True;state['stop_requested']=True;save()
    signal.signal(signal.SIGINT,stop_request);signal.signal(signal.SIGTERM,stop_request)
    def run(script,args,log):
        nonlocal child
        values=list(map(str,args));output_index=values.index('--output')+1
        original=Path(values[output_index]);active_log=log
        for attempt in range(3):
            active=Path(values[output_index])
            with active_log.open('w') as stream:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).parent/script),*values],
                                       stdout=stream,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;state['child_log']=str(active_log);save()
                code=child.wait();child=None
            if not code:return active
            text=active_log.read_text()
            if not recoverable_error(text) or attempt>=2 or len(state['recoveries'])>=3:
                raise RuntimeError(f'{script} exited {code}; see {active_log}')
            # Never repeat an ambiguous physics step. A fresh world/new episode
            # is required, and only optimizer-boundary model state is retained.
            event=dict(failed_log=str(active_log),attempt=attempt+1,wall_time=time.time())
            if script=='train_residual_phase.py':
                parent_index=values.index('--resume')+1;steps_index=values.index('--steps')+1
                from train_residual_phase import validate_parent
                parent=Path(values[parent_index]);target=validate_parent(parent,bc)['steps']+int(values[steps_index])
                checkpoint,steps=recovery_checkpoint(active,bc,parent,target)
                values[parent_index]=str(checkpoint);values[steps_index]=str(target-steps)
                state['latest_checkpoint']=str(checkpoint)
                state['additional_steps']=steps-initial
                event.update(checkpoint=str(checkpoint),saved_steps=steps)
            state['recoveries'].append(event);state['phase']='recovering';save()
            from residual_scene import ExperimentScene
            ExperimentScene(a.scene_root).start(f'recovery_{a.output.name}_{time.time_ns()}')
            values[output_index]=str(original.with_name(original.name+f'_retry_{attempt+1}'))
            active_log=log.with_name(log.stem+f'_retry_{attempt+1}'+log.suffix)
            state['phase']='training' if script=='train_residual_phase.py' else 'validation';save()
    def validate(checkpoint):
        steps=json.loads(checkpoint.with_name('training.json').read_text())['steps']
        folder=a.output/'validation'/f'step_{steps:06d}'
        state['phase']='validation';save()
        folder=run('evaluate_residual_validation.py',['--bc',bc,'--ppo',checkpoint,'--output',folder],
            a.output/f'validation_{steps:06d}.console.log')
        value=json.loads((folder/'validation.json').read_text())
        if not value['complete']:raise RuntimeError('Incomplete validation')
        entry=dict(steps=steps,checkpoint=str(checkpoint),summary=value['summary'])
        state['validation'].append(entry)
        # Validation selects among checkpoints; test set is never used here.
        best=max(state['validation'],key=lambda r:(r['summary']['success_rate'],
            r['summary']['final_stationary_rate'],-r['summary']['mean_exit_offset_m']))
        state['best_checkpoint']=best['checkpoint'];save()
    save()
    try:
        if not a.skip_baseline:validate(current)
        for i in range(a.max_additional_steps//1024):
            if stop:state['status']='stopped_between_chunks';break
            if time.time()-state['started_wall_time']>=a.hours*3600:
                state['status']='time_budget_reached';break
            steps=initial+(i+1)*1024;folder=a.output/'chunks'/f'step_{steps:06d}'
            state['phase']='training';state['target_steps']=steps;save()
            folder=run('train_residual_phase.py',['--bc',bc,'--resume',current,'--output',folder,
                '--steps','1024','--seed',str(19+i)],a.output/f'train_{steps:06d}.console.log')
            current=(folder/'residual_ppo.zip').resolve()
            state.update(latest_checkpoint=str(current),additional_steps=(i+1)*1024);save()
            if (i+1)%2==0 or stop or time.time()-state['started_wall_time']>=a.hours*3600:
                validate(current)
                if state['additional_steps']>=8192 and plateau(state['validation']):
                    state['status']='validation_plateau_candidate';break
        else:state['status']='step_budget_reached'
        latest_steps=json.loads(current.with_name('training.json').read_text())['steps']
        if not state['validation'] or state['validation'][-1]['steps']!=latest_steps:validate(current)
    except Exception as exc:
        state.update(status='failed',error=str(exc));raise
    finally:
        state.update(phase='idle',finished_wall_time=time.time());save();lock.close()


if __name__=='__main__':main()
