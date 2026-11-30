#!/usr/bin/env python3
"""External deadline for a hash-pinned experiment; never modify its protocol/source."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import time
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic


def identity(pid):
    try:
        root=Path('/proc')/str(pid)
        stat=root.joinpath('stat').read_text().rsplit(')',1)[1].split()
        if stat[0]=='Z':return None
        return dict(start_ticks=stat[19],argv=[v.decode() for v in root.joinpath('cmdline').read_bytes().split(b'\0') if v])
    except (FileNotFoundError,ProcessLookupError):return None


def same_supervisor(pid,start_ticks):
    current=identity(pid)
    return bool(current and current['start_ticks']==start_ticks and
        any(arg.endswith('/run_paper_abcd.py') or arg=='run_paper_abcd.py' for arg in current['argv']))


def inventory(root):
    latest={}
    for path in root.glob('[CD]_seed_*_train_*/**/training.json'):
        try:
            data=read_json_retry(path);model=path.with_name('residual_ppo.zip')
            if data.get('checkpoint_kind')!='optimizer_boundary' or not model.exists():continue
            if data.get('model_sha256')!=digest(model):continue
            parts=path.relative_to(root).parts[0].split('_');key=parts[0]+'_seed_'+parts[2]
            if key not in latest or data['steps']>latest[key]['steps']:
                latest[key]=dict(steps=data['steps'],checkpoint=str(model),
                    model_sha256=data['model_sha256'],case_cursor=data.get('case_cursor'))
        except (FileNotFoundError,ValueError,KeyError):continue
    state=read_json_retry(root/'progress.json')
    result=dict(time=time.time(),experiment_status=state['status'],stage=state.get('stage'),
        latest_valid_optimizer_boundaries=latest,selected=state.get('selected',{}),
        completed_bc_models=state.get('bc_models',{}),
        completed_test_blocks=len(state.get('test_results',[])),formal_test_opened=state.get('formal_test_opened',False),
        limitation='Incomplete rollout tails/partial evaluations are retained as raw records, not counted as completed experiments')
    write_json_atomic(root/'deadline_recovery_inventory.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--stop-at',required=True);a=p.parse_args()
    deadline=datetime.fromisoformat(a.stop_at)
    if deadline.tzinfo is None or not time.time()<deadline.timestamp()<=time.time()+26*3600:
        p.error('Explicit future timezone-aware deadline within 26 hours required')
    root=a.experiment.resolve();folder=root/'deadline_controller';folder.mkdir(exist_ok=False)
    experiment=read_json_retry(root/'progress.json');pid=experiment['pid'];who=identity(pid)
    if who is None or not same_supervisor(pid,who['start_ticks']):raise RuntimeError('Experiment supervisor is not running')
    shutil.copy2(Path(__file__),folder/'source_snapshot.py')
    state=dict(status='armed',pid=os.getpid(),supervisor_pid=pid,start_ticks=who['start_ticks'],
        stop_at=deadline.isoformat(),stop_at_epoch=deadline.timestamp(),started=time.time(),
        source_sha256=digest(Path(__file__)),protocol_sha256=digest(root/'protocol.json'),
        scope='External scheduling supplement only; original group budgets, source hashes, protocol and held-out selection rules unchanged',
        early_completion='Do not extend only one arm or retrain on the sealed test set; finish normally if all arms complete early')
    def save():write_json_atomic(folder/'progress.json',state)
    save()
    while time.time()<deadline.timestamp():
        experiment=read_json_retry(root/'progress.json')
        if experiment['status'] in ('complete','failed','stopped'):
            state.update(status='experiment_finished_before_deadline',experiment_status=experiment['status'],finished=time.time())
            inventory(root);save();return
        if not same_supervisor(pid,who['start_ticks']):
            state.update(status='supervisor_missing',finished=time.time());inventory(root);save();return
        state['last_checked']=time.time();save()
        time.sleep(min(15,max(.1,deadline.timestamp()-time.time())))
    if not same_supervisor(pid,who['start_ticks']):
        state.update(status='supervisor_missing_at_deadline',finished=time.time());save();return
    os.kill(pid,signal.SIGTERM)
    state.update(status='graceful_stop_requested',signal_sent=time.time());save()
    end=time.monotonic()+90
    while time.monotonic()<end:
        experiment=read_json_retry(root/'progress.json')
        if experiment['status'] in ('complete','failed','stopped') or not same_supervisor(pid,who['start_ticks']):break
        time.sleep(1)
    else:
        # A stuck worker may ignore the parent; kill only the verified stage group.
        child=experiment.get('child_pid');current=identity(child) if child else None
        expected=str(experiment.get('stage_output',''))
        owned=current and expected in current['argv'] and any(
            arg.endswith('/paper_abcd_train.py') or arg.endswith('/paper_abcd_evaluate.py') for arg in current['argv'])
        if owned and os.getpgid(child)==child:
            os.killpg(child,signal.SIGKILL);state['forced_worker_group']=child
            time.sleep(5)
        else:state['unresponsive_worker_not_killed']='Ownership could not be verified'
    result=inventory(root)
    state.update(status='deadline_handled',experiment_status=result['experiment_status'],finished=time.time())
    save()


if __name__=='__main__':main()
