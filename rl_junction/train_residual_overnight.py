#!/usr/bin/env python3
"""Wait for rollout experiment, select conservatively, continue until morning."""
import argparse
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
import statistics
from progress_io import read_json_retry,write_json_atomic


def selection(experiment):
    groups={length:[] for length in (64,256)}
    for arm in experiment['arms']:
        value=json.loads(Path(arm['evaluation']).read_text())
        if not value['complete']:raise ValueError('Incomplete comparison arm')
        groups[arm['rollout']].append((arm,value))
    if any(len(group)!=3 for group in groups.values()):raise ValueError('Need all three seed pairs')
    if any({arm['seed'] for arm,_ in group}!={41,42,43} for group in groups.values()):
        raise ValueError('Seed pairs must match')
    means={length:{key:statistics.mean(v['summary'][key] for _,v in group)
                   for key in ('success','exit_offset_m','projection_fraction','motion_sim_seconds')}
           for length,group in groups.items()}
    # Do not adopt a new rollout length based on a tiny noisy EV improvement.
    adopt=(means[256]['success']>=means[64]['success']
           and means[256]['exit_offset_m']<=means[64]['exit_offset_m']-.005
           and means[256]['projection_fraction']<=means[64]['projection_fraction']+.05)
    length=256 if adopt else 64
    parent=json.loads(Path(experiment['baseline']['ppo']).read_text())
    candidates=[(parent['checkpoint'],parent['summary'])]
    for arm,value in groups[length]:
        training=Path(arm['training']).with_name('residual_ppo.zip')
        candidates.append((str(training.resolve()),value['summary']))
    checkpoint,summary=max(candidates,key=lambda r:(r[1]['success'],r[1]['final_stationary'],-r[1]['exit_offset_m']))
    return dict(rollout=length,checkpoint=checkpoint,summary=summary,group_means=means,
                rule='Adopt 256 only if mean success does not decline, exit offset improves >=0.5 cm and projection fraction increases <=5 percentage points; otherwise retain 64. This is a pilot selection, not significance/convergence proof.')


def can_start(now,deadline,training_seconds,validation_seconds):
    return deadline-now>1.2*(training_seconds+validation_seconds)+120


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--bc',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stop-at',required=True)
    p.add_argument('--max-additional-steps',type=int,default=32768)
    p.add_argument('--scene-root',type=Path,default=Path('logs/residual_phase/20261117'))
    a=p.parse_args();deadline=datetime.fromisoformat(a.stop_at)
    if deadline.tzinfo is None:p.error('stop-at requires explicit timezone')
    deadline=deadline.timestamp()
    if not time.time()<deadline<=time.time()+24*3600:p.error('Deadline must be within next 24h')
    if a.max_additional_steps<1024 or a.max_additional_steps%1024:p.error('Step budget must be multiple of 1024')
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':p.error('Requires isolated domain47')
    from residual_scene import ExperimentScene
    from train_residual_phase import validate_parent
    from phase_junction_bc import digest
    from continue_residual_training import recoverable_error,recovery_checkpoint
    unique=open('/tmp/4wd_residual_overnight47.lock','w');fcntl.flock(unique,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False);a.bc=a.bc.resolve()
    state=dict(pid=os.getpid(),status='waiting_for_experiment',started_wall_time=time.time(),
               stop_at=a.stop_at,max_additional_steps=a.max_additional_steps,completed_chunks=[],
               validation=[],recoveries=[],bc_sha256=digest(a.bc),experiment=str(a.experiment),
               note='No new training near deadline; finish current stage and final validation. No deployment or claim of convergence.')
    path=a.output/'progress.json';stop=False;owned=False
    def save():write_json_atomic(path,state)
    def request_stop(*_):
        nonlocal stop
        stop=True;state['stop_requested']=True;save()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    names=['train_residual_overnight.py','train_residual_diagnostics.py','evaluate_residual_comparison.py',
           'critic_diagnostics.py','residual_phase_env.py','residual_scene.py','train_residual_phase.py','progress_io.py']
    state['sources']={name:digest(Path(__file__).parent/name) for name in names}
    for name in names:(snapshot/name).write_bytes((Path(__file__).parent/name).read_bytes())
    save();manager=ExperimentScene(a.scene_root);lock=open('/tmp/4wd_residual_training47.lock','w')
    training_times=[900.];validation_times=[900.]
    def report():
        lines=['# 隔夜訓練進度','',f"狀態：{state['status']}",f"截止設定：{a.stop_at}",'']
        if 'selection' in state:
            lines += [f"選用 rollout：{state['selection']['rollout']}；初始模型：{state['selection']['checkpoint']}",
                      f"最近保存模型：{state.get('latest_checkpoint')}",f"最佳已驗證模型：{state.get('best_checkpoint')}",'']
        lines += ['| 累計步數 | 成功率 | 出彎偏差 cm | 任務模擬秒 | 護欄投影比例 |',
                  '|---|---:|---:|---:|---:|']
        for r in state['validation']:
            s=r['summary'];lines.append(f"| {r['steps']} | {s['success']:.3f} | {100*s['exit_offset_m']:.3f} | {s['motion_sim_seconds']:.3f} | {s['projection_fraction']:.3f} |")
        lines += ['','保留原 BC、外部安全層及全部模型。此處為固定八案例驗證，不是泛化或收斂證明。']
        if state.get('error'):lines+=['',state['error']]
        (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    def stage(name,script,args):
        values=list(map(str,args));original=a.output/name
        for attempt in range(2):
            if any(digest(Path(__file__).parent/n)!=h for n,h in state['sources'].items()):
                raise RuntimeError('Source changed during overnight job')
            output=original if not attempt else original.with_name(original.name+'_retry_1')
            manager.start(f'overnight_{name}_{time.time_ns()}')
            log=a.output/(output.name+'.console.log');started=time.monotonic()
            state.update(status='running',stage=name,child_log=str(log));save();report()
            with log.open('w') as stream:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).parent/script),*values,
                                        '--output',str(output)],stdout=stream,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;save()
                try:code=child.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    raise RuntimeError('One-hour stage watchdog exceeded')
            if not code:return output,time.monotonic()-started
            if attempt or len(state['recoveries'])>=3 or not recoverable_error(log.read_text()):
                raise RuntimeError(f'{name} failed; see {log}')
            event=dict(stage=name,failed_log=str(log),time=time.time())
            if script=='train_residual_diagnostics.py':
                idx=values.index('--resume')+1;si=values.index('--steps')+1
                parent=Path(values[idx]);target=validate_parent(parent,a.bc)['steps']+int(values[si])
                cp,steps=recovery_checkpoint(output,a.bc,parent,target)
                values[idx]=str(cp);values[si]=str(target-steps)
                # This trainer uses equal-budget blocks of 256 steps.
                if int(values[si])%256:
                    values[idx]=str(parent);values[si]=str(target-validate_parent(parent,a.bc)['steps'])
                event['resume']=values[idx]
            state['recoveries'].append(event);save()
        raise AssertionError('unreachable')
    def evaluate(checkpoint):
        steps=validate_parent(checkpoint,a.bc)['steps']
        folder,duration=stage(f'validation_{steps:06d}','evaluate_residual_comparison.py',
                              ['--bc',a.bc,'--ppo',checkpoint,'--mode','ppo'])
        value=json.loads((folder/'evaluation.json').read_text())
        if not value['complete']:raise RuntimeError('Incomplete overnight validation')
        state['validation'].append(dict(steps=steps,checkpoint=str(checkpoint),summary=value['summary']))
        validation_times.append(duration)
        best=max(state['validation'],key=lambda r:(r['summary']['success'],r['summary']['final_stationary'],-r['summary']['exit_offset_m']))
        state['best_checkpoint']=best['checkpoint'];save();report()
    try:
        while not stop and time.time()<deadline:
            experiment=read_json_retry(a.experiment)
            if experiment['status']=='complete':break
            if experiment['status'] in ('failed','stopped_between_stages'):
                raise RuntimeError('Upstream comparison did not finish; do not silently adopt partial results')
            time.sleep(10)
        if stop or time.time()>=deadline:
            state['status']='deadline_or_stop_before_training';return
        chosen=selection(experiment);checkpoint=Path(chosen['checkpoint']);parent=validate_parent(checkpoint,a.bc)
        state.update(selection=chosen,initial_steps=parent['steps'],latest_checkpoint=str(checkpoint),
            best_checkpoint=str(checkpoint),validation=[dict(steps=parent['steps'],checkpoint=str(checkpoint),summary=chosen['summary'])]);save();report()
        while not stop and time.time()<deadline:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);owned=True;break
            except BlockingIOError:time.sleep(5)
        if not owned:state['status']='deadline_before_lock';return
        initial=parent['steps']
        for i in range(a.max_additional_steps//1024):
            if stop:state['status']='stopped_between_chunks';break
            if not can_start(time.time(),deadline,max(training_times[-3:]),max(validation_times[-3:])):
                state['status']='morning_deadline_reserve';break
            if shutil.disk_usage(a.output).free<2*1024**3:
                state['status']='disk_space_reserve';break
            steps=initial+(i+1)*1024
            folder,duration=stage(f'train_{steps:06d}','train_residual_diagnostics.py',
                ['--bc',a.bc,'--resume',checkpoint,'--rollout',chosen['rollout'],
                 '--seed',1000+i,'--steps',1024])
            checkpoint=(folder/'residual_ppo.zip').resolve()
            actual=validate_parent(checkpoint,a.bc)['steps']
            if actual!=steps:raise RuntimeError('Training budget mismatch')
            training_times.append(duration)
            state['completed_chunks'].append(dict(steps=steps,checkpoint=str(checkpoint)))
            state.update(latest_checkpoint=str(checkpoint),additional_steps=actual-initial);save();report()
            if (i+1)%2==0:evaluate(checkpoint)
        else:state['status']='step_budget_reached'
        reason=state['status']
        if state['validation'][-1]['checkpoint']!=str(checkpoint):evaluate(checkpoint)
        state['status']=reason if reason!='running' else 'morning_deadline_reserve'
    except Exception as exc:state.update(status='failed',error=str(exc));raise
    finally:
        state['finished_wall_time']=time.time();save();report()
        if owned:
            try:subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
                '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
                '--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
            except subprocess.TimeoutExpired:pass
        lock.close();unique.close()


if __name__=='__main__':main()
