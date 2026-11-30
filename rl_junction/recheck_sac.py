#!/usr/bin/env python3
"""Counterbalanced repeated BC/best/latest evaluation, then a gated 6144-step pilot."""
import argparse
import csv
import collections
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import digest
from progress_io import read_json_retry, write_json_atomic
from residual_scene import ExperimentScene, server_alive
from continue_sac_overnight import watch_failure, terminate
from train_residual_sac import validate_sac_checkpoint


def aggregate(evaluations):
    """Report failed endpoints separately from successful exit accuracy/time."""
    rows=[r for evaluation in evaluations for r in evaluation['episodes']]
    good=[r for r in rows if r['success']]
    mean=lambda key, data: statistics.mean(r[key] for r in data) if data else None
    return dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
        success_rate=mean('success',rows),stationary_rate=mean('final_stationary',rows),
        successful_offset_m=mean('exit_offset_m',good),
        successful_sim_seconds=mean('motion_sim_seconds',good),
        reward=mean('reward',rows),
        repeat_success_rates=[e['summary']['success'] for e in evaluations],
        failures=[dict(task=r['case']['task'],seed=r['case']['seed'],reason=r['reason'])
                  for r in rows if not r['success']])


def continuation_gate(summary):
    base=summary['bc'];candidate=summary['best']
    reasons=[]
    if candidate['stationary_rate']<1.:reasons.append('unconfirmed_final_stop')
    if candidate['success_rate']<base['success_rate']:reasons.append('lower_success_than_bc')
    if candidate['success_rate']<.95:reasons.append('candidate_success_below_95_percent')
    if (candidate['successful_offset_m'] is None or base['successful_offset_m'] is None or
            candidate['successful_offset_m']>base['successful_offset_m']+.005):
        reasons.append('candidate_offset_exceeds_bc_by_5mm')
    if any(f['reason']=='excessive_tilt' for f in candidate['failures']):
        reasons.append('candidate_tilt_requires_investigation')
    return dict(passed=not reasons,reasons=reasons,
        meaning='A pilot eligibility gate, not statistical proof of superiority or convergence')


def paired_comparison(entries, candidate, reference):
    repeats=[]
    for left,right in zip(entries[candidate],entries[reference]):
        a=left['episodes'];b=right['episodes']
        if [r['case'] for r in a]!=[r['case'] for r in b]:
            raise ValueError('Paired evaluation case mismatch')
        both=[(x,y) for x,y in zip(a,b) if x['success'] and y['success']]
        repeats.append(dict(success_delta=left['summary']['success']-right['summary']['success'],
            jointly_successful_cases=len(both),
            offset_delta_m=statistics.mean(x['exit_offset_m']-y['exit_offset_m'] for x,y in both) if both else None,
            sim_seconds_delta=statistics.mean(x['motion_sim_seconds']-y['motion_sim_seconds'] for x,y in both) if both else None))
    return dict(candidate=candidate,reference=reference,repeats=repeats,
        limitation='Conditional accuracy/time only for jointly successful pairs; success reported separately. Three repeats do not establish significance.')


def retrospective(root):
    """Use complete training episodes; chunk-ending partial returns are excluded."""
    bins={name:dict(episodes=[],partial=0) for name in ('early','middle','late')}
    for path in root.glob('train_*/rollout/transitions.jsonl'):
        step=int(path.parents[1].name.split('_')[1])
        group=bins['early' if step<20000 else 'middle' if step<40000 else 'late']
        episodes={}
        for line in path.open():
            row=json.loads(line)
            episode=episodes.setdefault(row['episode'],dict(components=collections.Counter()))
            episode['components'].update(row['reward_components']);episode['last']=row
        for episode in episodes.values():
            if episode['last']['reason']=='running':group['partial']+=1;continue
            group['episodes'].append(episode)
    result={}
    for name,group in bins.items():
        rows=group['episodes']
        result[name]=dict(complete_episodes=len(rows),excluded_partial_episodes=group['partial'],
            success_rate=statistics.mean(e['last']['success'] for e in rows),
            mean_reward=statistics.mean(sum(e['components'].values()) for e in rows),
            mean_components={k:statistics.mean(e['components'][k] for e in rows)
                             for k in rows[0]['components']},
            failure_reasons=dict(collections.Counter(e['last']['reason'] for e in rows if not e['last']['success'])))
    return dict(training_windows=result,
        findings=['Complete-episode mean return decreases; terminal failures and projection/progress terms contribute.',
            'Physical-unit residual penalties are much smaller than progress/terminal terms.',
            'Old validation failures lack per-step tilt/z records; their exact physical cause cannot be established retroactively.',
            'Growing stochastic standard deviation is a hypothesis to test, not proof it caused validation tilt (evaluation is deterministic).'],
        proposed_pilot=dict(actor_learning_rate=1e-5,exploration_anchor_coef=.01,
            log_std_target=-2.3,reward_changed=False,guards_changed=False,
            caveat='Combined small pilot; not an ablation assigning causality to each hyperparameter'))


def worker(bc, checkpoint, output, mode):
    from evaluate_residual_validation import validation_cases
    from diagnostic_sac_env import DiagnosticSACEnv
    import run_sac_smoke
    meta=validate_sac_checkpoint(checkpoint,bc)
    run_sac_smoke.CheckedSACEnv=DiagnosticSACEnv
    return run_sac_smoke.evaluate(bc,checkpoint,output,mode,meta['steps'],
                                  'stabilized',plan=validation_cases())


def physics_failures(folder):
    path=folder/'rollout/physics.jsonl'
    if not path.exists():return []
    rows=[json.loads(line) for line in path.open()]
    failed=[r for r in rows if r.get('reason')=='excessive_tilt']
    return [dict(terminal=r,preceding=[q for q in rows if q['event']=='step' and
        q['episode']==r['episode'] and r['step']-5<=q['step']<r['step']]) for r in failed]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bc',type=Path,required=True)
    p.add_argument('--best',type=Path,required=True)
    p.add_argument('--latest',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--worker-mode',choices=('bc','sac'))
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--no-train',action='store_true')
    a=p.parse_args()
    if a.worker_mode:
        worker(a.bc,a.checkpoint,a.output,a.worker_mode);return
    if a.repeats<3:p.error('At least three repeats are required')
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain47')
    a.bc=a.bc.resolve();a.best=a.best.resolve();a.latest=a.latest.resolve()
    validate_sac_checkpoint(a.best,a.bc);validate_sac_checkpoint(a.latest,a.bc)
    lock=open('/tmp/4wd_residual_training47.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    a.output.mkdir(parents=True,exist_ok=False)
    archive=a.output/'candidate_6912';archive.mkdir()
    for name in ('residual_sac.zip','replay_buffer.pkl','training.json'):
        shutil.copy2(a.best.with_name(name),archive/name)
    archive_cp=archive/'residual_sac.zip';validate_sac_checkpoint(archive_cp,a.bc)
    write_json_atomic(a.output/'retrospective.json',retrospective(a.best.parents[2]))
    write_json_atomic(archive/'preservation.json',dict(source=str(a.best),bc_sha256=digest(a.bc),
        files={f.name:digest(f) for f in archive.iterdir() if f.is_file()},
        purpose='Frozen candidate, not deployed; complete model/replay resume pair'))
    for file in archive.iterdir():file.chmod(0o444)
    models=dict(bc=archive_cp.resolve(),best=archive_cp.resolve(),latest=a.latest)
    scene=ExperimentScene('logs/residual_phase/20261117')
    state=dict(status='rechecking',pid=os.getpid(),started=time.time(),repeats=a.repeats,
        candidate=str(archive_cp.resolve()),bc=str(a.bc),bc_sha256=digest(a.bc),
        evaluations=[],recoveries=[],production_model_changed=False,
        protocol='Same eight cases/order and requested world seed within repeat; rotated model order across repeats. Physics determinism is not assumed.')
    snapshot=a.output/'source_snapshot';snapshot.mkdir()
    for name in ('recheck_sac.py','diagnostic_sac_env.py','stabilized_residual_sac.py',
                 'train_residual_sac.py','continue_sac_overnight.py'):
        shutil.copy2(Path(__file__).with_name(name),snapshot/name)
    writer=SummaryWriter(str(a.output/'tensorboard/recheck'))
    child=None;stopping=False
    def save():write_json_atomic(a.output/'progress.json',state)
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    save()
    try:
        entries={name:[] for name in models}
        for repeat in range(a.repeats):
            order=['bc','best','latest'];order=order[repeat%3:]+order[:repeat%3]
            for name in order:
                if stopping:raise InterruptedError('Stop requested')
                complete=None
                for attempt in range(3):
                    folder=a.output/f'repeat_{repeat+1}_{name}_attempt_{attempt}'
                    state.update(stage=folder.name,attempt=attempt);save()
                    reason=None
                    try:
                        state['simulation']=scene.start('recheck_'+folder.name+'_'+str(time.time_ns()),seed=240000+repeat)
                        server=read_json_retry(scene.state);save()
                        with folder.with_suffix('.console.log').open('w') as log:
                            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(folder),
                                 '--bc',str(a.bc),'--best',str(a.best),'--latest',str(a.latest),
                                 '--worker-mode','bc' if name=='bc' else 'sac','--checkpoint',str(models[name])]
                            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                            state['child_pid']=child.pid;save()
                            start=heartbeat=time.monotonic();last=None
                            while child.poll() is None:
                                f=folder/'rollout/transitions.jsonl'
                                token=(f.stat().st_mtime_ns,f.stat().st_size) if f.exists() else None
                                if token!=last:heartbeat=time.monotonic();last=token
                                reason='stop_requested' if stopping else watch_failure(False,server_alive(server),
                                    time.monotonic()-heartbeat,time.monotonic()-start,7200.)
                                if reason:terminate(child);break
                                time.sleep(1)
                            code=child.wait()
                        if code==0 and reason is None:
                            complete=read_json_retry(folder/'evaluation.json')
                            if not complete['complete'] or len(complete['episodes'])!=8:
                                raise RuntimeError('Incomplete comparison evaluation')
                            break
                        from continue_residual_training import recoverable_error
                        text=folder.with_suffix('.console.log').read_text()
                        if reason is None and not recoverable_error(text):
                            raise ValueError('Nonrecoverable evaluation error: '+text[-2000:])
                        reason=reason or 'transport_exception'
                    except (subprocess.TimeoutExpired,RuntimeError) as exc:
                        reason=repr(exc)
                    if stopping:raise InterruptedError('Stop requested')
                    state['recoveries'].append(dict(stage=folder.name,reason=reason));save()
                    if attempt==2:raise RuntimeError('Evaluation retry budget exhausted: '+str(reason))
                entries[name].append(complete)
                entry=dict(model=name,repeat=repeat+1,folder=str(folder),summary=complete['summary'],
                           tilt_diagnostics=physics_failures(folder))
                state['evaluations'].append(entry)
                for key,value in entry['summary'].items():writer.add_scalar(name+'/'+key,value,repeat+1)
                writer.flush();save()
                print('COMPLETED',repeat+1,name,json.dumps(entry['summary']),flush=True)
        summary={name:aggregate(values) for name,values in entries.items()}
        gate=continuation_gate(summary)
        report=dict(summary=summary,gate=gate,
            paired=[paired_comparison(entries,c,r) for c,r in [('best','bc'),('latest','bc'),('latest','best')]],
            physics_failures=[e for e in state['evaluations'] if e['tilt_diagnostics']],
            limitation='24 episodes/model, repeated fixed suite; not independent held-out testing or proof of convergence')
        write_json_atomic(a.output/'comparison.json',report)
        with (a.output/'comparison.csv').open('w',newline='') as stream:
            keys=['model','episodes','successes','success_rate','stationary_rate',
                  'successful_offset_m','successful_sim_seconds','reward']
            out=csv.DictWriter(stream,fieldnames=keys);out.writeheader()
            for name,value in summary.items():out.writerow(dict(model=name,**{k:value[k] for k in keys[1:]}))
        state['comparison']=report;state['status']='comparison_complete';save()
        if a.no_train or not gate['passed']:
            state['status']='training_held_for_diagnosis' if not gate['passed'] else 'comparison_complete'
            return
        # The continuation supervisor owns the same exclusive lock from here on.
        lock.close()
        state.update(status='refinement_training',stage='6144_step_pilot');save()
        deadline=datetime.now(timezone(timedelta(hours=8)))+timedelta(hours=4)
        cmd=[sys.executable,'-u',str(Path(__file__).with_name('continue_sac_overnight.py')),
            '--bc',str(a.bc),'--resume',str(archive_cp.resolve()),'--output',str(a.output/'refinement'),
            '--stop-at',deadline.isoformat(),'--max-additional-steps','6144','--refine']
        with (a.output/'refinement.console.log').open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child_pid']=child.pid;save()
            while child.poll() is None:
                if stopping:terminate(child);raise InterruptedError('Stop requested')
                time.sleep(1)
            if child.wait():raise RuntimeError('Refinement failed; inspect refinement.console.log')
        result=read_json_retry(a.output/'refinement/morning_summary.json')
        state.update(status='complete',refinement_summary=result,
            recommendation='Review repeated comparison and pilot validation before extending training')
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',error=repr(exc))
        raise
    finally:
        if child is not None and child.poll() is None:terminate(child)
        state['finished']=time.time();save();writer.flush();writer.close()
        if not lock.closed:lock.close()
        try:
            subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
                '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean',
                '--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
        except subprocess.TimeoutExpired:pass


if __name__=='__main__':main()
