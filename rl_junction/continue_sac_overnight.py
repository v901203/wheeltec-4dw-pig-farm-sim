#!/usr/bin/env python3
"""Deadline-bounded SAC continuation with replay checkpoints and crash recovery."""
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
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic
from residual_scene import ExperimentScene,server_alive
from train_residual_sac import validate_sac_checkpoint
from continue_residual_training import recoverable_error
from continue_calibrated_overnight import can_start_chunk


def choose_checkpoint(folder,bc,parent,target):
    best=Path(parent).resolve();steps=validate_sac_checkpoint(best,bc)['steps']
    paths=[Path(folder)/'final/residual_sac.zip',*Path(folder).glob('checkpoints/step_*/residual_sac.zip')]
    for path in paths:
        try:meta=validate_sac_checkpoint(path,bc)
        except (OSError,ValueError,KeyError):continue
        if steps<meta['steps']<=target:best,steps=path.resolve(),meta['steps']
    return best,steps


def rank(entry):
    s=entry['summary']
    return (s['success'],s['final_stationary'],-s['exit_offset_m'],
            -s['fsm_correction_fraction'],-s['motion_sim_seconds'])


def watch_failure(child_done,scene_running,idle_seconds,elapsed,remaining):
    if child_done:return None
    if not scene_running:return 'gazebo_process_exit'
    if remaining<=30:return 'deadline'
    if idle_seconds>180:return 'no_transition_heartbeat'
    if elapsed>1800:return 'stage_watchdog'
    return None


def terminate(child):
    if child.poll() is not None:return
    child.terminate()
    try:child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);child.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-at',required=True)
    p.add_argument('--max-additional-steps',type=int,default=65536)
    p.add_argument('--chunk-steps',type=int,default=1024)
    p.add_argument('--refine',action='store_true',help='Small-update exploration-anchored continuation')
    p.add_argument('--fault-once-after-steps',type=int,default=0,help='Recovery proof only: crash owned server after a saved boundary')
    p.add_argument('--skip-validation-for-recovery-test',action='store_true')
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':p.error('Isolated domain47 required')
    deadline=datetime.fromisoformat(a.stop_at)
    if deadline.tzinfo is None or not time.time()<deadline.timestamp()<=time.time()+24*3600:p.error('Explicit deadline within 24 hours required')
    deadline=deadline.timestamp()
    if a.chunk_steps<128 or a.chunk_steps%128 or a.max_additional_steps<a.chunk_steps or a.max_additional_steps%a.chunk_steps:p.error('Step budgets must be multiples of chunk size / 128')
    if a.skip_validation_for_recovery_test and not a.fault_once_after_steps:p.error('Only a deliberate crash recovery test may skip validation')
    a.bc=a.bc.resolve();current=a.resume.resolve();meta=validate_sac_checkpoint(current,a.bc)
    initial=meta['steps'];root=Path(__file__).parent
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='starting',pid=os.getpid(),started=time.time(),stop_at=a.stop_at,
        initial_steps=initial,additional_steps=0,max_additional_steps=a.max_additional_steps,
        latest_checkpoint=str(current),latest_validated_checkpoint=None,best_checkpoint=None,
        chunks=[],validation=[],recoveries=[],fault_injection=None,bc_sha256=digest(a.bc),
        protocol='Resume SAC actor/twin Q/target Q/optimizers/replay; no weight reset. New physics episode after restart; never replay ambiguous steps.',
        production_model_changed=False,refinement=a.refine)
    sources=['continue_sac_overnight.py','train_residual_sac.py','stabilized_residual_sac.py',
        'sac_residual.py','run_sac_smoke.py','residual_phase_env.py','fresh_critic.py',
        'residual_scene.py','evaluate_residual_validation.py','evaluate_sac_checkpoint.py',
        'progress_io.py','continue_calibrated_overnight.py','diagnostic_sac_env.py']
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    state['sources']={name:digest(root/name) for name in sources}
    for name in sources:(snapshot/name).write_bytes((root/name).read_bytes())
    shared=(a.output/'continuous_tensorboard').resolve();writer=SummaryWriter(str(shared/'validation'))
    scene=ExperimentScene('logs/residual_phase/20261117');child=None;stopping=False
    train_times=[900.];val_times=[900.]
    def save():
        write_json_atomic(a.output/'progress.json',state)
        write_json_atomic(a.output/'morning_summary.json',dict(state,
            best_validated=max(state['validation'],key=rank) if state['validation'] else None,
            latest_is_validated=state['latest_checkpoint']==state['latest_validated_checkpoint'],
            limitation='Fixed suite for monitoring/selection, not unseen testing or convergence evidence.'))
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def check_sources():
        if digest(a.bc)!=state['bc_sha256'] or any(digest(root/n)!=h for n,h in state['sources'].items()):raise RuntimeError('Frozen BC or source changed during unattended SAC training')
    def retain(folder,parent,target):
        nonlocal current
        cp,steps=choose_checkpoint(folder,a.bc,parent,target)
        if steps>validate_sac_checkpoint(current,a.bc)['steps']:
            current=cp;state.update(latest_checkpoint=str(cp),additional_steps=steps-initial)
        return cp,steps
    def stage(name,training=False,target=None):
        nonlocal child,current
        started_all=time.monotonic()
        for attempt in range(4):
            if stopping:raise InterruptedError('Stop requested')
            if time.time()>=deadline-40:raise TimeoutError('Morning deadline')
            check_sources()
            folder=a.output/(name if not attempt else f'{name}_retry_{attempt}')
            log=a.output/(folder.name+'.console.log')
            state.update(status='running',stage=name,attempt=attempt,stage_output=str(folder),child_log=str(log));save()
            parent=current;reason=None;code=None
            try:
                state['simulation']=scene.start('sac_night_'+folder.name+'_'+str(time.time_ns()))
                server=read_json_retry(scene.state);save()
                if training:
                    remaining=target-validate_sac_checkpoint(parent,a.bc)['steps']
                    if remaining<=0:return parent,time.monotonic()-started_all
                    args=[str(root/'train_residual_sac.py'),'--bc',str(a.bc),'--resume',str(parent),
                        '--variant','stabilized','--output',str(folder),'--steps',str(remaining),
                        '--seed',str(20262000+len(state['chunks'])),'--shared-tensorboard',str(shared)]
                    if a.refine:args.append('--refine')
                else:
                    args=[str(root/'evaluate_sac_checkpoint.py'),'--bc',str(a.bc),'--checkpoint',str(current),'--output',str(folder)]
                with log.open('w') as stream:
                    child=subprocess.Popen([sys.executable,'-u',*args],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    state['child_pid']=child.pid;save()
                    started=time.monotonic();last_heartbeat=started;last_token=None
                    while child.poll() is None:
                        files=[folder/'rollout/transitions.jsonl',folder/'progress.json',folder/'evaluation.json']
                        token=tuple((f.stat().st_mtime_ns,f.stat().st_size) if f.exists() else None for f in files)
                        if token!=last_token:last_token=token;last_heartbeat=time.monotonic()
                        if training and a.fault_once_after_steps and state['fault_injection'] is None:
                            threshold=initial+a.fault_once_after_steps
                            candidates=list(folder.glob('checkpoints/step_*/training.json'))
                            for candidate in candidates:
                                value=read_json_retry(candidate)
                                if value['steps']>=threshold and server_alive(server):
                                    cp=candidate.with_name('residual_sac.zip');validate_sac_checkpoint(cp,a.bc)
                                    if os.getpgid(server['pid'])!=server['pid']:raise RuntimeError('Refusing fault injection into unowned process group')
                                    state['fault_injection']=dict(time=time.time(),pid=server['pid'],checkpoint=str(cp),steps=value['steps']);save()
                                    os.killpg(server['pid'],signal.SIGKILL);break
                        reason='stop_requested' if stopping else watch_failure(False,server_alive(server),time.monotonic()-last_heartbeat,time.monotonic()-started,deadline-time.time())
                        if reason:terminate(child);break
                        time.sleep(1)
                    code=child.wait()
            except (RuntimeError,subprocess.TimeoutExpired,FileNotFoundError) as exc:
                if 'Gazebo' not in str(exc) and not isinstance(exc,subprocess.TimeoutExpired):raise
                reason='scene_start_failure: '+str(exc)
                log.write_text(reason+'\n')
            if training and folder.exists():retain(folder,parent,target)
            save()
            if stopping:raise InterruptedError('Stopped; optimizer-boundary checkpoint retained')
            if reason=='deadline':raise TimeoutError('Morning deadline; latest checkpoint retained')
            if code==0 and reason is None:
                if training:
                    final=folder/'final/residual_sac.zip';value=validate_sac_checkpoint(final,a.bc)
                    if value['steps']!=target:raise RuntimeError('SAC target step count mismatch')
                    current=final.resolve();state.update(latest_checkpoint=str(current),additional_steps=target-initial);save()
                    return current,time.monotonic()-started_all
                return folder,time.monotonic()-started_all
            text=log.read_text() if log.exists() else ''
            if reason is None and code is not None and code<0:reason='trainer_signal_exit_'+str(code)
            recoverable=reason is not None or recoverable_error(text)
            if not recoverable or attempt==3 or len(state['recoveries'])>=20:
                raise RuntimeError(f'{name} failed: {reason or code}; inspect {log}')
            state['recoveries'].append(dict(stage=name,attempt=attempt+1,reason=reason or 'transport_exception',
                failed_log=str(log),checkpoint=str(current),steps=validate_sac_checkpoint(current,a.bc)['steps'],time=time.time()))
            save();time.sleep(min(5*(attempt+1),15))
        raise AssertionError('unreachable')
    def evaluate():
        step=validate_sac_checkpoint(current,a.bc)['steps']
        folder,duration=stage('validation_'+str(step))
        data=read_json_retry(folder/'evaluation.json')
        if not data['complete'] or len(data['episodes'])!=8:raise RuntimeError('Incomplete eight-case SAC validation')
        entry=dict(steps=step,checkpoint=str(current),summary=data['summary'],source=str(folder/'evaluation.json'))
        state['validation'].append(entry);state['latest_validated_checkpoint']=str(current)
        state['best_checkpoint']=max(state['validation'],key=rank)['checkpoint'];val_times.append(duration)
        for key,value in entry['summary'].items():writer.add_scalar('validation/'+key,value,step)
        writer.add_scalar('recovery/count',len(state['recoveries']),step);writer.flush();save()
        keys=['success','final_stationary','exit_offset_m','motion_sim_seconds','fsm_correction_fraction','blocked_fraction']
        with (a.output/'validation.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=['steps',*keys]);out.writeheader()
            for row in state['validation']:out.writerow(dict(steps=row['steps'],**{k:row['summary'][k] for k in keys}))
    save()
    try:
        if not a.skip_validation_for_recovery_test:evaluate()
        for index in range(a.max_additional_steps//a.chunk_steps):
            if stopping:raise InterruptedError('Stop requested')
            if not can_start_chunk(time.time(),deadline,max(train_times[-3:]),max(val_times[-3:])):
                state['status']='deadline_reserve';break
            if shutil.disk_usage(a.output).free<4*1024**3:state['status']='disk_reserve';break
            target=validate_sac_checkpoint(current,a.bc)['steps']+a.chunk_steps
            cp,duration=stage('train_'+str(target),True,target)
            state['chunks'].append(dict(steps=target,checkpoint=str(cp),seconds=duration));train_times.append(duration);save()
            diagnostics=read_json_retry(cp.parent.parent/'actor_diagnostics_final.json')
            if diagnostics['near_limit_fraction']>.1:state['status']='actor_saturation';break
            if not a.skip_validation_for_recovery_test and (index+1)*a.chunk_steps%2048==0:
                evaluate()
                history=state['validation']
                if history[-1]['summary']['final_stationary']<1 or (len(history)>=3 and all(v['summary']['success']<.875 for v in history[-2:])):
                    state['status']='validation_regression';break
                if a.refine:
                    baseline=history[0]['summary'];latest=history[-1]['summary']
                    regression=(latest['success']<baseline['success'] or
                        (len(history)>=3 and all(v['summary']['exit_offset_m']>
                            baseline['exit_offset_m']+.01 for v in history[-2:])))
                    if regression:
                        state['status']='refinement_validation_regression';break
        else:state['status']='step_budget_reached'
        result=state['status']
        if not a.skip_validation_for_recovery_test and state['latest_validated_checkpoint']!=str(current) and time.time()<deadline-120 and not stopping:evaluate()
        state['status']=result
    except InterruptedError as exc:state.update(status='stopped',error=str(exc))
    except TimeoutError as exc:state.update(status='deadline',error=str(exc))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:
        if child is not None and child.poll() is None:terminate(child)
        state['finished']=time.time();save();writer.flush();writer.close()
        try:subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control','--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
        except subprocess.TimeoutExpired:pass
        lock.close()


if __name__=='__main__':main()
