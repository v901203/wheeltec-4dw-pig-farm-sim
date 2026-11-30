#!/usr/bin/env python3
"""One-seed 512-step integration pilot, four validation cases, preserved evidence."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from phase_junction_bc import ROOT, contract, digest
from progress_io import read_json_retry, write_json_atomic
from residual_scene import ExperimentScene, server_alive
from continue_sac_overnight import watch_failure, terminate
from continue_residual_training import recoverable_error
from continue_paper_c import boundary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    variant=p.add_mutually_exclusive_group()
    variant.add_argument('--mask-only',dest='mask_only',action='store_true')
    variant.add_argument('--experimental-exit-objective',dest='mask_only',action='store_false')
    p.set_defaults(mask_only=True);a=p.parse_args();output=a.output.resolve()
    if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':
        p.error('Isolated experiment domain47 required')
    lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original=ROOT/'logs/residual_phase/20261124/paper_abcd_01'
    continuation=ROOT/'logs/residual_phase/20261125/c_critic_continuation_01'
    chosen=read_json_retry(continuation/'results.json')['selected']['22']
    parent=Path(chosen['checkpoint']);bc=original/'A_seed_22_bc/model.pt'
    anchor=ROOT/'logs/residual_phase/20261117/bc/model.pt'
    meta=read_json_retry(parent.with_name('training.json'));target=meta['steps']+512
    if digest(parent)!=meta['model_sha256'] or digest(bc)!=meta['paper_bc_sha256']:
        raise ValueError('Frozen model hash mismatch')
    output.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).parent
    names=['run_actor_credit_pilot.py','actor_credit.py','train_actor_credit.py','paper_abcd_models.py',
        'paper_abcd_env.py','paper_abcd_train.py','paper_abcd_evaluate.py','residual_phase_env.py',
        'train_residual_diagnostics.py','watch_paper_convergence.py','diagnostic_sac_env.py','fresh_critic.py',
        'sac_residual.py','critic_diagnostics.py','train_residual_phase.py','residual_scene.py','continue_paper_c.py']
    snapshot=output/'source_snapshot';snapshot.mkdir()
    sources={n:digest(source/n) for n in names}
    for n in names:shutil.copy2(source/n,snapshot/n)
    shutil.copy2(original/'training_cases.json',output/'training_cases.json')
    cases=read_json_retry(original/'validation_cases.json')[:4]
    write_json_atomic(output/'validation_cases.json',cases)
    protocol=dict(schema='actor_credit_pilot_v1',seed=22,parent=str(parent),parent_sha256=digest(parent),
        bc=str(bc),bc_sha256=digest(bc),anchor=str(anchor),anchor_sha256=digest(anchor),
        additional_steps=512,target_steps=target,starting_case_cursor=meta['case_cursor'],
        reward_variant='legacy_mask_only' if a.mask_only else 'incremental_projection_and_causal_exit_alignment',
        alignment='Exit opposite-wall fit only; dense -.01*cost; success -2*cost; cost=clip((lateral/.07)^2+(yaw/.1)^2,0,4); no pose reward',
        action_mask='Unowned dimensions have no sampling/log-likelihood/entropy; turn translation disabled in density as in physical contract',
        scope='Integration pilot only, one seed and four existing validation cases; not formal test/convergence or proof of improvement',
        comparison='Original legacy-reward evaluator for both policies; actual new training reward separately retained',
        runtime_contract=contract(),sources=sources,
        cases_sha256={n:digest(output/n) for n in ('training_cases.json','validation_cases.json')})
    write_json_atomic(output/'protocol.json',protocol)
    for n in ('protocol.json','training_cases.json','validation_cases.json'):(output/n).chmod(0o444)
    state=dict(status='starting',pid=os.getpid(),started=time.time(),protocol_sha256=digest(output/'protocol.json'),
               recoveries=[],production_model_changed=False,formal_test_opened=False)
    def save():write_json_atomic(output/'progress.json',state)
    save();child=None;stopping=False;scene=ExperimentScene('logs/residual_phase/20261117')
    def stop(*_):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    monitor_log=(output/'convergence_monitor.console.log').open('w')
    monitor=subprocess.Popen([sys.executable,'-u',str(source/'watch_paper_convergence.py'),
        '--experiment',str(output),'--output',str(output/'convergence_monitor')],stdout=monitor_log,stderr=subprocess.STDOUT)
    def frozen():
        if any(digest(source/n)!=sha for n,sha in sources.items()):raise ValueError('Pilot source changed')
        if digest(parent)!=protocol['parent_sha256'] or digest(bc)!=protocol['bc_sha256']:raise ValueError('Parent changed')
        if contract()!=protocol['runtime_contract']:raise ValueError('Runtime changed')
        if any(digest(output/n)!=sha for n,sha in protocol['cases_sha256'].items()):raise ValueError('Cases changed')
    def run(name,script,args,training=False):
        nonlocal child
        args=list(map(str,args))
        for attempt in range(2):
            if stopping:raise InterruptedError('Stop requested')
            frozen();folder=output/(name if not attempt else name+'_retry_1')
            state.update(status='running',stage=name,stage_output=str(folder));save()
            state['simulation']=scene.start('actor_credit_'+folder.name+'_'+str(time.time_ns()),seed=12345)
            server=read_json_retry(scene.state);save()
            with (output/(folder.name+'.console.log')).open('w') as log:
                child=subprocess.Popen([sys.executable,'-u',str(source/script),*args,'--output',str(folder)],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                state['child_pid']=child.pid;save();start=heartbeat=time.monotonic();token=None;reason=None
                while child.poll() is None:
                    paths=[folder/'progress.json',folder/'evaluation.json',folder/'rollout/transitions.jsonl']
                    current=tuple((f.stat().st_size,f.stat().st_mtime_ns) if f.exists() else None for f in paths)
                    if current!=token:heartbeat=time.monotonic();token=current
                    reason=watch_failure(False,server_alive(server),time.monotonic()-heartbeat,time.monotonic()-start,3600.)
                    if stopping:reason='stop_requested'
                    if reason:terminate(child);break
                    time.sleep(1)
                code=child.wait()
            if stopping:raise InterruptedError('Stop requested')
            if not code and reason is None:return folder
            logtext=(output/(folder.name+'.console.log')).read_text()
            # Never retry completed physical outcomes in validation. Retain all
            # partial evidence and stop rather than silently washing out failure.
            if not training or attempt or not(reason or recoverable_error(logtext)):
                raise RuntimeError(f'{name} failed: {reason}; {logtext[-1500:]}')
            steps,cp=boundary(folder,Path(args[args.index('--parent')+1]),target)
            state['recoveries'].append(dict(stage=name,reason=reason,resume=str(cp),steps=steps));save()
            if steps==target:return cp.parent
            args[args.index('--parent')+1]=str(cp);args[args.index('--steps')+1]=str(target-steps)
        raise AssertionError('Unreachable')
    try:
        args=['--anchor',anchor,'--bc',bc,'--parent',parent,'--seed',22,
            '--cases',output/'training_cases.json','--steps',512]
        args+=['--mask-only'] if a.mask_only else ['--experimental-exit-objective']
        folder=run(f'C_seed_22_train_{target}','train_actor_credit.py',args,True)
        cp=folder/'residual_ppo.zip' if (folder/'residual_ppo.zip').exists() else folder/'final/residual_ppo.zip'
        final=read_json_retry(cp.with_name('training.json'))
        if final['steps']!=target or digest(cp)!=final['model_sha256']:raise ValueError('Wrong pilot endpoint')
        state['checkpoint']=str(cp);save()
        folder=run('validation','paper_abcd_evaluate.py',['--anchor',anchor,'--bc',bc,'--ppo',cp,'--cases',output/'validation_cases.json'])
        result=read_json_retry(folder/'evaluation.json')
        if not result['complete'] or len(result['episodes'])!=4:raise ValueError('Incomplete pilot validation')
        baseline=read_json_retry(Path(chosen['evaluation']))
        if [r['case'] for r in baseline['episodes'][:4]]!=cases:raise ValueError('Baseline case mismatch')
        report=dict(complete=True,checkpoint=str(cp),additional_steps=512,
            validation=result,baseline_reference=baseline['episodes'][:4],baseline_source=chosen['evaluation'],
            limitation='Four validation cases and one seed, original baseline not rerun; simulation variability and combined changes prevent causal performance claims')
        write_json_atomic(output/'results.json',report)
        state.update(status='complete',finished=time.time());save()
    except BaseException as exc:
        state.update(status='stopped' if isinstance(exc,InterruptedError) else 'failed',error=repr(exc),finished=time.time());save();raise
    finally:
        if child is not None and child.poll() is None:terminate(child)
        try:monitor.wait(timeout=15)
        except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
        monitor_log.close()
        subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control',
            '--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','2000',
            '--req','pause: true'],capture_output=True,timeout=5)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':main()
