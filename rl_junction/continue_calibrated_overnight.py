#!/usr/bin/env python3
"""Continue the calibrated Dict-observation PPO until an explicit local deadline."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic
from train_residual_phase import validate_parent
from continue_residual_training import recoverable_error,recovery_checkpoint
from residual_scene import ExperimentScene
from torch.utils.tensorboard import SummaryWriter


def can_start_chunk(now,deadline,training_seconds,validation_seconds):
    return deadline-now > 1.25*(training_seconds+validation_seconds)+120


def validation_regressed(history):
    if not history:return False
    if history[-1]['summary']['final_stationary']<1.:return True
    return len(history)>=3 and all(v['summary']['success']<.875 for v in history[-2:])


def rank_validation(entry):
    s=entry['summary']
    return (s['success'],s['final_stationary'],-s['exit_offset_m'],-s['fsm_fraction'],-s['motion_sim_seconds'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-at',required=True);p.add_argument('--max-additional-steps',type=int,default=65536)
    a=p.parse_args()
    deadline=datetime.fromisoformat(a.stop_at)
    if deadline.tzinfo is None:p.error('Deadline needs explicit UTC offset')
    deadline=deadline.timestamp()
    if not time.time()<deadline<=time.time()+24*3600:p.error('Deadline must be within the next 24 hours')
    if a.max_additional_steps<1024 or a.max_additional_steps%1024:p.error('Step budget must be a multiple of 1024')
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain47 / partition4wd_env_47')
    a.bc=a.bc.resolve();current=a.resume.resolve();parent=validate_parent(current,a.bc)
    baseline=read_json_retry(a.baseline)
    if parent.get('critic_mode')!='fresh' or not baseline['complete'] or baseline['steps']!=parent['steps']:
        raise ValueError('Expected completed fresh-critic checkpoint and matching baseline validation')
    if Path(baseline['checkpoint']).resolve()!=current or baseline['bc_sha256']!=digest(a.bc):
        raise ValueError('Baseline belongs to a different checkpoint/BC')
    a.output.mkdir(parents=True,exist_ok=False)
    initial=parent['steps']
    state=dict(pid=os.getpid(),status='starting',started=time.time(),stop_at=a.stop_at,
        initial_steps=initial,additional_steps=0,max_additional_steps=a.max_additional_steps,
        latest_checkpoint=str(current),best_checkpoint=str(current),latest_validated_checkpoint=str(current),
        baseline_checkpoint=str(current),baseline_sha256=digest(current),bc_sha256=digest(a.bc),
        chunks=[],validation=[dict(steps=initial,checkpoint=str(current),summary=baseline['summary'],
            critic=baseline.get('critic',{}),source=str(a.baseline.resolve()))],recoveries=[],
        protocol='1024-step continuation chunks; eight fixed validation cases every 2048 steps and at end. Preserve actor/value/optimizer; no critic reset. Original external safety; bounded alignment disabled.',
        selection='Representative calibrated seed45 checkpoint. Validation selects a candidate only; no deployment or convergence/generalization claim.')
    sources=['continue_calibrated_overnight.py','train_fresh_critic.py','fresh_critic.py',
        'train_residual_diagnostics.py','critic_diagnostics.py','residual_phase_env.py','residual_scene.py',
        'train_residual_phase.py','evaluate_residual_comparison.py','evaluate_residual_validation.py',
        'progress_io.py','continue_residual_training.py']
    source_root=Path(__file__).parent;snapshot=a.output/'source_snapshot';snapshot.mkdir()
    state['sources']={name:digest(source_root/name) for name in sources}
    for name in sources:(snapshot/name).write_bytes((source_root/name).read_bytes())
    lock=open('/tmp/4wd_residual_training47.lock','w');owned=False;child=None;stopping=False
    scene=ExperimentScene('logs/residual_phase/20261117')
    shared_tb=(a.output/'continuous_tensorboard').resolve()
    validation_writer=SummaryWriter(str(shared_tb/'validation'))
    training_times=[900.];validation_times=[900.]
    def save():
        write_json_atomic(a.output/'progress.json',state)
        best=max(state['validation'],key=rank_validation)
        report=dict(status=state['status'],stop_at=a.stop_at,initial_steps=initial,
            additional_steps=state['additional_steps'],latest_checkpoint=state['latest_checkpoint'],
            best_validated=best,latest_validated_checkpoint=state['latest_validated_checkpoint'],
            latest_is_validated=state['latest_checkpoint']==state['latest_validated_checkpoint'],
            completed_chunks=len(state['chunks']),validation=state['validation'],recoveries=state['recoveries'],
            error=state.get('error'),production_model_changed=False,
            limitation='Fixed validation suite used for candidate selection; not an unseen test or proof of convergence.')
        write_json_atomic(a.output/'morning_summary.json',report)
    def request_stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    save()
    def check_sources():
        if any(digest(source_root/name)!=value for name,value in state['sources'].items()):
            raise RuntimeError('Source changed during unattended training')
    def retain_partial(folder,parent_path,target):
        nonlocal current
        checkpoint,steps=recovery_checkpoint(folder,a.bc,parent_path,target)
        final=folder/'residual_ppo.zip'
        if final.exists():
            try:
                meta=validate_parent(final,a.bc)
                if meta['steps']==target:checkpoint,steps=final.resolve(),target
            except (OSError,ValueError,KeyError):pass
        if steps>validate_parent(current,a.bc)['steps']:
            current=checkpoint
            state.update(latest_checkpoint=str(current),additional_steps=steps-initial)
        return checkpoint,steps
    def stage(name,script,args,training=False):
        nonlocal child
        original=a.output/name;values=list(map(str,args))
        total_duration=0.
        for attempt in range(2):
            if stopping:raise InterruptedError('Stop requested')
            if time.time()>=deadline-40:raise TimeoutError('Morning deadline reached')
            check_sources()
            folder=original if not attempt else original.with_name(original.name+'_retry_1')
            sim=scene.start('calibrated_night_'+folder.name+'_'+str(time.time_ns()))
            log=a.output/(folder.name+'.console.log')
            state.update(status='running',stage=name,stage_output=str(folder),child_log=str(log),simulation=sim);save()
            started=time.time();timeout=min(3600.,deadline-started-30.)
            if timeout<=0:raise TimeoutError('Morning deadline reached during scene startup')
            parent_path=Path(values[values.index('--resume')+1]) if training else None
            target=validate_parent(parent_path,a.bc)['steps']+int(values[values.index('--steps')+1]) if training else None
            with log.open('w') as stream:
                child=subprocess.Popen([sys.executable,'-u',str(source_root/script),*values,'--output',str(folder)],
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['child_pid']=child.pid;save()
                timed_out=False
                try:code=child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out=True;child.terminate()
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    code=child.returncode
            total_duration+=time.time()-started
            if training and (code or timed_out or stopping):retain_partial(folder,parent_path,target);save()
            if stopping:raise InterruptedError('Stop requested; saved optimizer-boundary checkpoint retained')
            if timed_out:raise TimeoutError('Stage watchdog or morning deadline reached')
            if not code:return folder,total_duration
            if attempt or len(state['recoveries'])>=3 or not recoverable_error(log.read_text()):
                raise RuntimeError(f'{name} failed; inspect {log}')
            event=dict(stage=name,failed_log=str(log),time=time.time())
            if training:
                cp,steps=retain_partial(folder,parent_path,target)
                if steps==target:
                    state['recoveries'].append(dict(event,resume=str(cp),training_complete=True));save()
                    return folder,total_duration
                values[values.index('--resume')+1]=str(cp)
                values[values.index('--steps')+1]=str(target-steps)
                event.update(resume=str(cp),remaining_steps=target-steps)
            state['recoveries'].append(event);save()
        raise AssertionError('Unreachable retry state')
    def evaluate(checkpoint):
        steps=validate_parent(checkpoint,a.bc)['steps']
        folder,duration=stage('validation_'+str(steps),'evaluate_residual_comparison.py',
            ['--bc',a.bc,'--ppo',checkpoint,'--mode','ppo'])
        value=read_json_retry(folder/'evaluation.json')
        if not value['complete']:raise RuntimeError('Incomplete validation')
        entry=dict(steps=steps,checkpoint=str(checkpoint),summary=value['summary'],
            critic=value.get('critic',{}),source=str(folder/'evaluation.json'))
        state['validation'].append(entry);state['latest_validated_checkpoint']=str(checkpoint)
        state['best_checkpoint']=max(state['validation'],key=rank_validation)['checkpoint']
        validation_times.append(duration);save()
        for key,metric in value['summary'].items():validation_writer.add_scalar('validation/'+key,metric,steps)
        for group,metrics in value.get('critic',{}).items():
            for key,metric in metrics.items():
                if metric is not None:validation_writer.add_scalar('critic_validation/'+group+'/'+key,float(metric),steps)
        validation_writer.flush()
        fields=['steps','success','exit_offset_m','motion_sim_seconds','fsm_fraction','projection_fraction']
        with (a.output/'validation.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in state['validation']:
                writer.writerow(dict(steps=row['steps'],**{k:row['summary'][k] for k in fields if k!='steps'}))
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);owned=True
        for index in range(a.max_additional_steps//1024):
            if stopping:raise InterruptedError('Stopped between chunks')
            if not can_start_chunk(time.time(),deadline,max(training_times[-3:]),max(validation_times[-3:])):
                state['status']='deadline_reserve';break
            if shutil.disk_usage(a.output).free<2*1024**3:
                state['status']='disk_reserve';break
            target=validate_parent(current,a.bc)['steps']+1024
            folder,duration=stage('train_'+str(target),'train_fresh_critic.py',
                ['--bc',a.bc,'--resume',current,'--critic-mode','fresh','--seed',1000+index,'--steps',1024,
                 '--shared-tensorboard',shared_tb],training=True)
            current=(folder/'residual_ppo.zip').resolve();actual=validate_parent(current,a.bc)['steps']
            if actual!=target:raise RuntimeError('Continuation step count mismatch')
            training_times.append(duration)
            state['chunks'].append(dict(steps=actual,checkpoint=str(current),seconds=duration))
            state.update(latest_checkpoint=str(current),additional_steps=actual-initial);save()
            if (index+1)%2==0:
                evaluate(current)
                if validation_regressed(state['validation']):
                    state['status']='validation_regression';break
        else:state['status']='step_budget_reached'
        reason=state['status']
        if state['latest_validated_checkpoint']!=str(current) and not stopping and time.time()<deadline-120:
            evaluate(current)
        state['status']=reason if reason!='running' else 'deadline_reserve'
    except InterruptedError as exc:state.update(status='stopped',error=str(exc))
    except TimeoutError as exc:state.update(status='deadline_or_stage_timeout',error=str(exc))
    except Exception as exc:state.update(status='failed',error=str(exc));raise
    finally:
        state['finished']=time.time();save()
        if owned:
            try:subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control','--reqtype',
                'ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
            except subprocess.TimeoutExpired:pass
        validation_writer.flush();validation_writer.close();lock.close()


if __name__=='__main__':main()
