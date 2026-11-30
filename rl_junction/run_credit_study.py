#!/usr/bin/env python3
"""48-case eligibility, paired three-seed continuations, then a new sealed test."""
import argparse
import csv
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
from phase_junction_bc import ROOT, contract, digest
from progress_io import read_json_retry, write_json_atomic
from residual_scene import ExperimentScene, server_alive
from continue_sac_overnight import watch_failure, terminate
from continue_residual_training import recoverable_error
from continue_paper_c import boundary
from complete_paper_tests import merge_prefix, result_summary
from credit_study_metrics import ARMS, SEEDS, GATE, sealed_cases, eligibility, selection_score, final_summary, validate_outcomes


def training_args(arm, anchor, bc, parent, seed, cases, steps):
    shared=['--anchor',str(anchor),'--bc',str(bc),'--seed',str(seed),'--cases',str(cases),'--steps',str(steps)]
    if arm=='original':
        return 'paper_abcd_train.py',['ppo',*shared,'--architecture','mlp','--resume',str(parent)]
    if arm=='masked':
        return 'train_actor_credit.py',[*shared,'--parent',str(parent),'--mask-only','--controlled-study']
    raise ValueError('Unknown study arm')


def checked_checkpoint(path, bc):
    path=Path(path);m=read_json_retry(path.with_name('training.json'))
    if digest(path)!=m['model_sha256'] or digest(bc)!=m['paper_bc_sha256'] or m['architecture']!='mlp':
        raise ValueError('Checkpoint/BC/architecture mismatch')
    return m


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();output=a.output.resolve()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        parser.error('Requires isolated domain47/partition4wd_env_47')
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=ROOT/'logs/residual_phase/20261124/paper_abcd_01'
    continuation=ROOT/'logs/residual_phase/20261125/c_critic_continuation_01'
    pilot=ROOT/'logs/residual_phase/20261126/actor_credit_mask_only_01'
    if not read_json_retry(old/'results.json')['complete'] or read_json_retry(continuation/'progress.json')['status']!='complete':
        raise ValueError('Previous experiments must be complete')
    original_protocol=read_json_retry(old/'protocol.json')
    if json.loads(json.dumps(contract()))!=original_protocol['runtime_contract']:
        raise ValueError('Frozen BC/runtime contract changed')
    if any(digest(old/name)!=sha for name,sha in original_protocol['case_file_sha256'].items()):
        raise ValueError('Original case manifests changed')
    training=read_json_retry(old/'training_cases.json');validation=read_json_retry(old/'validation_cases.json')
    test=sealed_cases(training,validation,read_json_retry(old/'sealed_test_cases.json'))
    anchor=ROOT/'logs/residual_phase/20261117/bc/model.pt'
    candidates=dict(original=read_json_retry(continuation/'results.json')['selected']['22']['checkpoint'],
                    masked=read_json_retry(pilot/'results.json')['checkpoint'])
    models={}
    for seed in SEEDS:
        parent=continuation/f'C_seed_{seed}_train_12288/final/residual_ppo.zip'
        bc=old/f'A_seed_{seed}_bc/model.pt';meta=checked_checkpoint(parent,bc)
        if meta['steps']!=12288 or not meta['complete']:
            raise ValueError('Expected each completed latest12288 parent')
        models[str(seed)]=dict(parent=str(parent),parent_sha256=digest(parent),bc=str(bc),bc_sha256=digest(bc))
    for arm,cp in candidates.items():
        meta=checked_checkpoint(cp,models['22']['bc'])
        if arm=='masked' and (meta.get('actor_credit_version')!='v1' or meta.get('objective')!='legacy_reward_mask_only'):
            raise ValueError('Only the original-reward masked pilot is eligible')
    output.mkdir(parents=True,exist_ok=False);scripts=Path(__file__).parent
    names=['run_credit_study.py','credit_study_metrics.py','train_actor_credit.py','actor_credit.py',
        'paper_abcd_train.py','paper_abcd_models.py','paper_abcd_env.py','paper_abcd_evaluate.py',
        'residual_phase_env.py','fresh_critic.py','diagnostic_sac_env.py','sac_residual.py',
        'train_residual_diagnostics.py','critic_diagnostics.py','train_residual_phase.py',
        'residual_scene.py','residual_dynamics.py','watch_paper_convergence.py','complete_paper_tests.py',
        'continue_paper_c.py','continue_sac_overnight.py','continue_residual_training.py','progress_io.py',
        'run_paper_abcd.py']
    snapshots=output/'source_snapshot';snapshots.mkdir()
    sources={name:digest(scripts/name) for name in names}
    for name in names:shutil.copy2(scripts/name,snapshots/name)
    for name,data in [('training_cases.json',training),('validation_cases.json',validation),('sealed_test_cases.json',test)]:
        write_json_atomic(output/name,data)
    pins={str(anchor):digest(anchor),str(anchor.with_suffix('.json')):digest(anchor.with_suffix('.json')),
          str(old/'results.json'):digest(old/'results.json')}
    for item in models.values():
        for path in (Path(item['parent']),Path(item['parent']).with_name('training.json'),Path(item['bc']),Path(item['bc']).with_suffix('.json')):
            pins[str(path)]=digest(path)
    for path in map(Path,candidates.values()):
        pins[str(path)]=digest(path);pins[str(path.with_name('training.json'))]=digest(path.with_name('training.json'))
    protocol=dict(schema='credit_study_v1',seeds=list(SEEDS),arms=list(ARMS),
        recheck=dict(candidates=candidates,repeats=3,cases_per_repeat=8,total_cases=48,
            scene_seeds=[12345+100*i for i in range(3)],gate=GATE,
            order='Alternate original/masked order across repetitions',
            purpose='Eligibility only; candidate step8192 vs pilot8704 budgets differ; no causal training claim'),
        paired_training=dict(models=models,initial_steps=12288,additional_steps_per_arm_per_seed=6144,
            total_new_steps=36864,chunk_steps=2048,validation_interval=2048,
            controlled='Within each seed both arms start from identical weights/Adam/case_cursor and original reward, BC, scene and PPO hyperparameters. Masked differs only in ineffective-action density/sampling.',
            seed_behavior='Existing workers reinitialize sampling RNG to the paired seed each chunk; both arms use the same behavior. Equal step budgets/case plan, episode counts may differ.',
            parent_choice='Latest12288 checkpoints retain the existing critic calibration; old selected checkpoints are used only for eligibility, not paired training parents.'),
        validation='Initial parent evaluated once per seed and shared physically identical deterministic control for both arms; thereafter eight cases per checkpoint/arm. Rank success, final stop, successful-only offset, time.',
        final_test=dict(cases_per_seed=16,total_cases=96,scope='New same-range geometries, disjoint from training/validation/old formal test; no expanded randomization',
            access='All six selections and hashes frozen before any final test episode; initial selections mean no learned gain'),
        gate_failure='Finish after all48 eligibility outcomes; no training/test and no threshold changes',
        recovery='At most six infrastructure recoveries; training only from complete optimizer boundaries; completed evaluation successes AND failures retained and never rerun',
        limits=dict(hours=18,disk_reserve_gb=6),runtime_contract=contract(),sources=sources,pinned_files=pins,
        case_file_sha256={name:digest(output/name) for name in ('training_cases.json','validation_cases.json','sealed_test_cases.json')},
        nominal_scene=read_json_retry(continuation/'progress.json')['simulation'],
        selection_only_on_validation=True,production_model_changed=False)
    write_json_atomic(output/'protocol.json',protocol)
    for name in ('protocol.json','training_cases.json','validation_cases.json','sealed_test_cases.json'):(output/name).chmod(0o444)
    state=dict(status='starting',phase='recheck',pid=os.getpid(),started=time.time(),
        protocol_sha256=digest(output/'protocol.json'),recheck=[],validation=[],test=[],recoveries=[],
        expected_recheck_cases=48,expected_test_cases=96,expected_training_steps_if_eligible=36864,
        training_started=False,formal_test_opened=False,production_model_changed=False,latest={},additional_steps={})
    def save():
        state.update(updated=time.time(),completed_recheck_cases=sum(len(b['episodes']) for b in state['recheck']),
            completed_test_cases=sum(len(b['episodes']) for b in state['test']),
            completed_paired_training_steps=sum(state['additional_steps'].values()))
        write_json_atomic(output/'progress.json',state)
    save();writer=SummaryWriter(str(output/'tensorboard/study'));scene=ExperimentScene('logs/residual_phase/20261117')
    child=None;stopping=False;monitors=[];deadline=time.monotonic()+18*3600
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    handlers={s:signal.signal(s,stop) for s in (signal.SIGTERM,signal.SIGINT)}
    def frozen():
        if digest(output/'protocol.json')!=state['protocol_sha256']:raise ValueError('Protocol changed')
        if any(digest(path)!=sha for path,sha in pins.items()):raise ValueError('Original input changed')
        if any(digest(scripts/n)!=sha for n,sha in sources.items()):raise ValueError('Study source changed')
        if any(digest(output/n)!=sha for n,sha in protocol['case_file_sha256'].items()):raise ValueError('Cases changed')
        if contract()!=protocol['runtime_contract']:raise ValueError('Runtime contract changed')
        if stopping:raise InterruptedError('Stop requested; completed outcomes/checkpoints retained')
        if time.monotonic()>=deadline:raise TimeoutError('18-hour budget reached')
        if shutil.disk_usage(output).free<6*1024**3:raise RuntimeError('Disk reserve reached')
    def recovery(event):
        state['recoveries'].append(event);save()
        if len(state['recoveries'])>6:raise RuntimeError('Recovery budget exhausted')
    def start_scene(name,seed):
        frozen()
        sim=scene.start('credit_study_'+name.replace('/','_')+'_'+str(time.time_ns()),seed=seed)
        if any(sim[key]!=protocol['nominal_scene'][key] for key in ('sha256','world_sha256')):
            raise ValueError('Scene geometry differs from previous study')
        state['simulation']=sim;save();return read_json_retry(scene.state)
    def worker(script,args,folder,server):
        nonlocal child
        frozen();state.update(status='running',stage_output=str(folder));save()
        with folder.with_suffix('.console.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'-u',str(scripts/script),*map(str,args),'--output',str(folder)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child_pid']=child.pid;save();start=heartbeat=time.monotonic();token=None;reason=None
            while child.poll() is None:
                paths=[folder/'progress.json',folder/'evaluation.json',folder/'rollout/transitions.jsonl']
                now=tuple((p.stat().st_size,p.stat().st_mtime_ns) if p.exists() else None for p in paths)
                if now!=token:heartbeat=time.monotonic();token=now
                reason=watch_failure(False,server_alive(server),time.monotonic()-heartbeat,time.monotonic()-start,deadline-time.monotonic())
                if stopping:reason='stop_requested'
                if reason:terminate(child);break
                time.sleep(1)
            code=child.wait()
        if stopping:raise InterruptedError('Stop requested; complete prefixes retained')
        text=folder.with_suffix('.console.log').read_text()
        if not code and reason is None:return None
        if reason or recoverable_error(text):return reason or 'recoverable_worker_error'
        raise RuntimeError(f'Worker failed: {folder}; {text[-1800:]}')
    def evaluate(name,bc,cp,cases,scene_seed=12345):
        block=output/name;block.mkdir(parents=True,exist_ok=False);rows=[];segments=[]
        state['stage']=name;save()
        for attempt in range(3):
            folder=block/f'segment_{attempt}'
            plan=block/f'segment_{attempt}_cases.json';write_json_atomic(plan,cases[len(rows):])
            try:server=start_scene(name,scene_seed)
            except RuntimeError as exc:
                recovery(dict(stage=name,startup_error=repr(exc),attempt=attempt))
                if attempt==2:raise
                continue
            args=['--anchor',anchor,'--bc',bc,'--ppo',cp,'--cases',plan]
            reason=worker('paper_abcd_evaluate.py',args,folder,server)
            result=folder/'evaluation.json'
            if result.exists():
                data=read_json_retry(result)
                if data['bc_sha256']!=digest(bc) or data['ppo_sha256']!=digest(cp):raise ValueError('Evaluation model mismatch')
                rows=merge_prefix(rows,data['episodes'],cases)
                validate_outcomes(rows)
                segments.append(dict(path=str(result),sha256=digest(result),complete_cases=len(data['episodes'])))
                merged=dict(complete=len(rows)==len(cases),episodes=rows,segments=segments,cases=cases,
                    bc_sha256=digest(bc),ppo_sha256=digest(cp),steps=checked_checkpoint(cp,bc)['steps'])
                write_json_atomic(block/'evaluation.json',merged)
            if len(rows)==len(cases):
                merged.update(summary=result_summary(rows));write_json_atomic(block/'evaluation.json',merged)
                return merged,str(block/'evaluation.json')
            if reason is None:raise ValueError('Worker returned without all evaluation cases')
            recovery(dict(stage=name,attempt=attempt,reason=reason,retained_cases=len(rows)))
        raise RuntimeError('Evaluation recovery exhausted; completed outcomes retained')
    def train(arm,seed,target):
        key=f'{arm}_{seed}';parent=Path(state['latest'][key]);bc=models[str(seed)]['bc']
        arm_root=output/arm;name=f'C_seed_{seed}_train_{target}';current=parent
        state['stage']=f'{arm}/{name}';save()
        for attempt in range(3):
            folder=arm_root/(name if not attempt else name+f'_retry_{attempt}')
            script,args=training_args(arm,anchor,bc,current,seed,output/'training_cases.json',target-checked_checkpoint(current,bc)['steps'])
            try:server=start_scene(f'{arm}_{name}',12345)
            except RuntimeError as exc:
                recovery(dict(stage=state['stage'],startup_error=repr(exc),attempt=attempt))
                if attempt==2:raise
                continue
            reason=worker(script,args,folder,server)
            steps,cp=boundary(folder,current,target)
            checked_checkpoint(cp,bc)
            if steps==target:return str(cp)
            if reason is None:raise ValueError('Training stopped at wrong step count')
            recovery(dict(stage=state['stage'],attempt=attempt,reason=reason,resume=str(cp),steps=steps))
            current=cp
        raise RuntimeError('Training recovery exhausted')
    def add_validation(arm,seed,cp,data,path):
        steps=checked_checkpoint(cp,models[str(seed)]['bc'])['steps']
        entry=dict(arm=arm,seed=seed,steps=steps,additional_steps=steps-12288,checkpoint=str(cp),
            evaluation=path,score=selection_score(data),summary=data['summary'])
        state['validation'].append(entry)
        for key,value in data['summary'].items():writer.add_scalar(f'validation/{arm}/seed_{seed}/{key}',value,steps)
        writer.flush();save()
    def write_episode_table(name,blocks):
        with (output/name).open('w',newline='') as stream:
            keys=['arm','seed','repeat','case_seed','task','success','reason','final_stationary',
                  'exit_offset_m','motion_sim_seconds','reward','fsm_correction_fraction']
            table=csv.DictWriter(stream,fieldnames=keys);table.writeheader()
            for block in blocks:
                for row in block['episodes']:
                    table.writerow(dict(arm=block['arm'],seed=block.get('seed',22),repeat=block.get('repeat',''),
                        case_seed=row['case']['seed'],task=row['case']['task'],**{k:row[k] for k in keys[5:]}))
    try:
        for rep in range(3):
            for arm in ARMS if rep%2==0 else tuple(reversed(ARMS)):
                data,path=evaluate(f'recheck_{rep}_{arm}',models['22']['bc'],candidates[arm],validation,12345+100*rep)
                state['recheck'].append(dict(arm=arm,repeat=rep,episodes=data['episodes'],evaluation=path));save()
                for key,value in data['summary'].items():writer.add_scalar(f'recheck/{arm}/{key}',value,rep+1)
                writer.flush();write_episode_table('recheck_episodes.csv',state['recheck'])
        gate=eligibility(state['recheck'],validation);state['gate']=gate
        write_json_atomic(output/'eligibility.json',gate);save()
        if not gate['passed']:
            state.update(status='complete',phase='stopped_after_recheck',finished=time.time(),training_started=False)
            save();write_json_atomic(output/'results.json',state);return
        state.update(phase='paired_training',training_started=True);save()
        for arm in ARMS:
            folder=output/arm;folder.mkdir();shutil.copy2(output/'protocol.json',folder/'protocol.json')
            write_json_atomic(folder/'progress.json',dict(status='running'))
            log=(folder/'convergence_monitor.console.log').open('w')
            proc=subprocess.Popen([sys.executable,'-u',str(scripts/'watch_paper_convergence.py'),
                '--experiment',str(folder),'--output',str(folder/'convergence_monitor')],stdout=log,stderr=subprocess.STDOUT)
            monitors.append((proc,log,folder))
        for seed in SEEDS:
            parent=models[str(seed)]['parent']
            data,path=evaluate(f'initial_seed_{seed}',models[str(seed)]['bc'],parent,validation)
            for arm in ARMS:
                state['latest'][f'{arm}_{seed}']=parent;state['additional_steps'][f'{arm}_{seed}']=0
                add_validation(arm,seed,parent,data,path)
        for chunk,target in enumerate((14336,16384,18432)):
            for index,seed in enumerate(SEEDS):
                for arm in ARMS if (chunk+index)%2==0 else tuple(reversed(ARMS)):
                    cp=train(arm,seed,target);key=f'{arm}_{seed}';state['latest'][key]=cp
                    state['additional_steps'][key]=target-12288;save()
                    data,path=evaluate(f'validation_{arm}_{seed}_{target}',models[str(seed)]['bc'],cp,validation)
                    add_validation(arm,seed,cp,data,path)
        selected={f'{arm}_{seed}':max([e for e in state['validation'] if e['arm']==arm and e['seed']==seed],key=lambda x:x['score'])
                  for arm in ARMS for seed in SEEDS}
        frozen_selection=dict(protocol_sha256=state['protocol_sha256'],selected=selected,
            model_sha256={key:digest(value['checkpoint']) for key,value in selected.items()},frozen_before_test=True)
        write_json_atomic(output/'frozen_selection.json',frozen_selection);(output/'frozen_selection.json').chmod(0o444)
        selection_hash=digest(output/'frozen_selection.json');state.update(phase='sealed_test',selected=selected,selection_sha256=selection_hash);save()
        for index,seed in enumerate(SEEDS):
            for arm in ARMS if index%2==0 else tuple(reversed(ARMS)):
                if digest(output/'frozen_selection.json')!=selection_hash:raise ValueError('Final selection changed')
                if any(digest(e['checkpoint'])!=frozen_selection['model_sha256'][key] for key,e in selected.items()):
                    raise ValueError('Selected checkpoint changed')
                state['formal_test_opened']=True;save()
                data,path=evaluate(f'test_{arm}_{seed}',models[str(seed)]['bc'],selected[f'{arm}_{seed}']['checkpoint'],test)
                state['test'].append(dict(arm=arm,seed=seed,episodes=data['episodes'],evaluation=path));save()
                write_episode_table('test_episodes.csv',state['test'])
                for key,value in data['summary'].items():writer.add_scalar(f'test/{arm}/seed_{seed}/{key}',value,selected[f'{arm}_{seed}']['steps'])
                writer.flush()
        state.update(status='complete',phase='complete',finished=time.time(),summary=final_summary(state['test']))
        save();write_json_atomic(output/'results.json',state)
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',error=repr(exc),finished=time.time());save();raise
    finally:
        if child is not None and child.poll() is None:terminate(child)
        writer.flush();writer.close()
        for proc,log,folder in monitors:
            write_json_atomic(folder/'progress.json',dict(status=state['status']))
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
            log.close()
        try:
            subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
                '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000',
                '--req','pause: true'],capture_output=True,timeout=5)
        finally:
            for sig,handler in handlers.items():signal.signal(sig,handler)
            fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
