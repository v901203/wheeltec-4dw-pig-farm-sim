#!/usr/bin/env python3
"""Independent physical recovery data and frozen-critic failure audit; no fitting."""
import argparse
import csv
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
from rough_demo_common import Case, TASKS
from evaluate_residual_validation import validation_cases
from evaluate_paired_critics import paired_rollout, same_actor
from fresh_critic import FreshCriticEnv
from critic_diagnostics import discounted_returns, value_metrics
from phase_junction_bc import digest
from progress_io import write_json_atomic
from residual_scene import ExperimentScene
from train_residual_phase import validate_parent


def recovery_plan(seed=31000000):
    """Four training patterns and two reserved diagnostic patterns per task."""
    rng = np.random.default_rng(seed)
    cases = []
    for pattern, (offset, yaw) in enumerate(((.025,.06),(.065,.13),(.095,.19),(.12,.24),(.08,.16),(.11,.21))):
        for index, task in enumerate(TASKS):
            sign = -1 if (pattern+index)%2 else 1
            cases.append(Case(task, seed+pattern*100+index,
                'train' if pattern<4 else 'diagnostic', 'independent_recovery_'+str(pattern),
                (-6.18,0.,6.18)[(pattern+index)%3],
                sign*(offset+float(rng.uniform(-.004,.004))),
                -sign*(yaw+float(rng.uniform(-.01,.01))), .3))
    def signature(c): return (c.task,c.junction_y,round(c.lateral_m,6),round(c.yaw_offset_rad,6),c.cruise_m_s)
    old = {signature(c) for c in validation_cases()}
    if any(signature(c) in old or c.seed in {v.seed for v in validation_cases()} for c in cases):
        raise ValueError('Recovery plan overlaps fixed validation cases')
    train = {signature(c) for c in cases if c.split=='train'}
    if any(signature(c) in train for c in cases if c.split=='diagnostic'):
        raise ValueError('Training/diagnostic overlap')
    return cases


def supervisor_snapshot(controller, stamp):
    def age(name):
        value = getattr(controller,name,None)
        return None if value is None else max(0.,float(stamp-value))
    metric = controller.progress_metric()
    return dict(scan_stamp=float(stamp), phase=controller.state, owner=controller.full_owner,
        correction_count=int(controller.correction_count), correction_elapsed_s=age('correction_started'),
        no_progress_elapsed_s=age('progress_stamp'), measured_age_s=age('measured_stamp'),
        turn_reposition_attempts=int(controller.turn_reposition_attempts),
        exit_stable_frames=int(controller.exit_stable_frames),
        current_metric=None if metric is None else float(metric[0]),
        progress_best=None if controller.progress_best is None else float(controller.progress_best),
        relocalizing=controller.relocalization is not None, obstacle_hold=controller.obstacle is not None,
        external_paused=bool(controller.external_paused))


class RecoveryDataEnv(FreshCriticEnv):
    def step(self, action):
        before = supervisor_snapshot(self.c,self.env.scan_stamp)
        obs,r,done,truncated,info = super().step(action)
        after = supervisor_snapshot(self.c,self.env.scan_stamp)
        return obs,r,done,truncated,dict(info,supervisor_before=before,supervisor_after=after)


def audit_episode(rows, gamma, terminated):
    if not terminated: return {}, np.full(len(rows),np.nan)
    target = discounted_returns([r['reward'] for r in rows],gamma)
    metrics = {}
    for name in ('before','after'):
        values = np.array([r['value_'+name] for r in rows])
        metrics[name] = dict(full=value_metrics(target,values),
            final_20=value_metrics(target[-20:],values[-20:]),
            negative_return_high_prediction_count=int(np.sum((target<0.) & (values>10.))))
    return metrics,target


def summarize_collection(root, state):
    groups={}
    for split in ('train','diagnostic'):
        for outcome in ('success','failure'):
            for recovery in ('all','fsm_recovery'):
                selected=[e for e in state['episodes'] if e['case']['split']==split
                    and e['success']==(outcome=='success') and e['terminated']
                    and (recovery=='all' or e['fsm_correction_steps']>0 or e['return_to_center_count']>0)]
                if not selected:continue
                arrays=[]
                for episode in selected:
                    with np.load(root/episode['trace']) as d:
                        arrays.append({key:d[key].copy() for key in ('returns','value_before','value_after')})
                targets=np.concatenate([r['returns'] for r in arrays])
                values={}
                for name in ('before','after'):
                    predictions=np.concatenate([r['value_'+name] for r in arrays])
                    tail_target=np.concatenate([r['returns'][-20:] for r in arrays])
                    tail_pred=np.concatenate([r['value_'+name][-20:] for r in arrays])
                    values[name]=dict(full=value_metrics(targets,predictions),final_20=value_metrics(tail_target,tail_pred),
                        negative_return_high_prediction_count=int(np.sum((targets<0.) & (predictions>10.))))
                groups[split+'/'+outcome+'/'+recovery]=dict(episodes=len(selected),critics=values)
    audit=dict(complete=state['complete'],cases_completed=len(state['episodes']),groups=groups,
        failures_observed=sum(not e['success'] for e in state['episodes']),
        terminated_failures=sum(not e['success'] and e['terminated'] for e in state['episodes']),
        truncations=sum(e['truncated'] for e in state['episodes']),
        exclusion='Time-limited or interrupted episodes are retained as traces but excluded from unbootstrapped return metrics.',
        fitting_performed=False,production_model_changed=False,
        interpretation='Training and reserved diagnostic episodes reported separately; a missing failure group means no complete failures collected, not zero failure error.')
    write_json_atomic(root/'failure_audit.json',audit)
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True); p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=31000000)
    a=p.parse_args()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Requires isolated domain 47 / partition 4wd_env_47')
    for path in (a.before,a.after):
        if validate_parent(path,a.bc).get('critic_mode')!='fresh':
            p.error('Expected fresh critic input contract')
    torch.set_num_threads(1)
    before=PPO.load(a.before,device='cpu'); after=PPO.load(a.after,device='cpu'); same_actor(before,after)
    if before.gamma!=after.gamma: raise ValueError('Discount factors differ')
    cases=recovery_plan(a.seed); a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='starting',complete=False,pid=os.getpid(),started=time.time(),
        plan=[asdict(c) for c in cases],episodes=[],episodes_total=len(cases),
        purpose='Frozen actor data collection and failure-value audit, no gradient updates',
        input_contract_unchanged=True, safety_conditions_unchanged=True,
        weights=dict(before=digest(a.before),after=digest(a.after),bc=digest(a.bc)),
        limitations='Cases intentionally vary initial pose; this batch is not a nominal success-rate benchmark. Diagnostic cases are reserved from fitting. No failures are manufactured or required for completion.')
    snapshot=a.output/'source_snapshot'; snapshot.mkdir()
    for name in ('collect_critic_recovery.py','evaluate_paired_critics.py','fresh_critic.py',
                 'critic_diagnostics.py','residual_phase_env.py','residual_scene.py'):
        source=Path(__file__).parent/name; (snapshot/name).write_bytes(source.read_bytes())
    def save(): write_json_atomic(a.output/'collection.json',state)
    save(); lock=open('/tmp/4wd_residual_training47.lock','w')
    writer=SummaryWriter(str(a.output/'tensorboard')); table=(a.output/'episodes.csv').open('w',newline='')
    fields=['case_index','split','task','success','reason','steps','fsm_correction_steps','return_to_center_count','before_mse','after_mse']
    csv_writer=csv.DictWriter(table,fieldnames=fields); csv_writer.writeheader()
    env=None; owned=False; deadline=time.monotonic()+5400
    def stop(*_): raise InterruptedError('Collection interrupted or exceeded 90-minute watchdog')
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGALRM,stop)
    signal.alarm(5400)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); owned=True
        scene=ExperimentScene('logs/residual_phase/20261117')
        for start in range(0,len(cases),4):
            state['simulation']=scene.start('critic_recovery_'+str(time.time_ns()),seed=a.seed+start)
            env=RecoveryDataEnv(a.bc,a.output/f'block_{start//4}/rollout',cases=cases[start:start+4],critic_mode='fresh')
            for index,case in enumerate(cases[start:start+4],start=start):
                if time.monotonic()>deadline: raise TimeoutError('Collection time budget exceeded')
                state.update(status='running',current_case=index,split=case.split); save()
                rows,actor_obs,critic_obs,done,truncated=paired_rollout(env,before,after)
                metrics,target=audit_episode(rows,before.gamma,done); last=rows[-1]
                corrections=sum(r['fsm_correction'] for r in rows)
                returns=sum(r['phase'].startswith('TURN') and r['next_phase'] in ('CENTER','RETURN_CENTER') for r in rows)
                row=dict(case_index=index,case=asdict(case),success=last['success'],reason=last['reason'],
                    final_stationary=last['final_stationary'],steps=len(rows),terminated=done,truncated=truncated,
                    fsm_correction_steps=corrections,return_to_center_count=returns,critic=metrics,
                    trace=f'case_{index:02d}.npz',supervisor_trace=f'case_{index:02d}.jsonl')
                np.savez_compressed(a.output/row['trace'],actor_observations=actor_obs,critic_observations=critic_obs,
                    rewards=[r['reward'] for r in rows],returns=target,value_before=[r['value_before'] for r in rows],
                    value_after=[r['value_after'] for r in rows],actions=[r['action'] for r in rows],
                    phases=[r['phase'] for r in rows],terminated=done,truncated=truncated)
                with (a.output/row['supervisor_trace']).open('w') as f:
                    for record in rows:f.write(json.dumps(record)+'\n')
                state['episodes'].append(row)
                csv_writer.writerow(dict(case_index=index,split=case.split,task=case.task,success=last['success'],
                    reason=last['reason'],steps=len(rows),fsm_correction_steps=corrections,return_to_center_count=returns,
                    before_mse=metrics.get('before',{}).get('full',{}).get('mse'),after_mse=metrics.get('after',{}).get('full',{}).get('mse')))
                table.flush()
                prefix='collection/'+case.split
                for key,value in dict(success=float(last['success']),fsm_correction_steps=corrections,return_to_center_count=returns).items():
                    writer.add_scalar(prefix+'/'+key,value,index+1)
                for name,groups in metrics.items():
                    for group in ('full','final_20'):
                        for key,value in groups[group].items():
                            if value is not None:writer.add_scalar(prefix+'/'+name+'/'+group+'/'+key,value,index+1)
                audit=summarize_collection(a.output,state)
                for group,summary in audit['groups'].items():
                    for name,values in summary['critics'].items():
                        for metric in ('mse','bias','explained_variance'):
                            value=values['full'][metric]
                            if value is not None:writer.add_scalar('failure_audit/'+group+'/'+name+'/'+metric,value,index+1)
                writer.flush(); save(); print(json.dumps(row),flush=True)
            env.close(); env=None
        state.update(status='complete',complete=True)
    except BaseException as exc:
        state.update(status='failed',error=str(exc)); raise
    finally:
        signal.alarm(0)
        if env is not None:env.close()
        if owned:
            import subprocess
            try:subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control','--reqtype',
                'ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000','--req','pause: true'],capture_output=True,timeout=5)
            except subprocess.TimeoutExpired:pass
        state['finished']=time.time(); save(); writer.flush();writer.close();table.close();lock.close()
        summarize_collection(a.output,state)


if __name__=='__main__':main()
