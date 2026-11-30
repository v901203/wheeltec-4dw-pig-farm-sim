#!/usr/bin/env python3
"""Read-only live convergence views; never alter the frozen paper experiment."""
import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path
import re
import signal
import statistics
import time
from torch.utils.tensorboard import SummaryWriter
from phase_junction_bc import digest
from progress_io import read_json_retry,write_json_atomic


def read_complete_lines(path,offset):
    if not path.exists():return [],offset
    with path.open('rb') as stream:
        stream.seek(offset);payload=stream.read()
    end=payload.rfind(b'\n')+1
    if not end:return [],offset
    return [json.loads(line) for line in payload[:end].splitlines() if line.strip()],offset+end


def mean(values):return statistics.mean(values) if values else 0.


class Series:
    def __init__(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        self.writer=SummaryWriter(str(folder/'tensorboard'))
        self.step_file=(folder/'step_metrics.csv').open('w',newline='')
        self.step_csv=csv.DictWriter(self.step_file,fieldnames=['step','window_samples','reward_mean','reward_std','projection_fraction','blocked_fraction'])
        self.step_csv.writeheader()
        self.episode_file=(folder/'episode_metrics.csv').open('w',newline='')
        self.episode_csv=csv.DictWriter(self.episode_file,fieldnames=['step','completed_episode','task','return','success','reason','rolling20_return_mean','rolling20_return_std','rolling20_success_rate'])
        self.episode_csv.writeheader()
        self.window=deque(maxlen=128);self.episodes=deque(maxlen=20)
        self.task_episodes={};self.count=0;self.last_step=-1

    def transition(self,row,step,episode_totals):
        reward=sum(row['reward_components'].values());self.window.append((reward,row))
        task=row['case']['task'];episode=row['episode']
        episode_totals[episode]=episode_totals.get(episode,0.)+reward
        self.last_step=max(self.last_step,step)
        if step%32==0:
            values=[r for r,x in self.window]
            point=dict(step=step,window_samples=len(values),reward_mean=mean(values),
                reward_std=statistics.pstdev(values),
                projection_fraction=mean([float(x['projection']) for r,x in self.window]),
                blocked_fraction=mean([float(x['blocked']) for r,x in self.window]))
            self.step_csv.writerow(point);self.step_file.flush()
            for k,v in point.items():
                if k!='step':self.writer.add_scalar('dense_steps/'+k,v,step)
            for phase in sorted({x['phase'] for r,x in self.window}):
                self.writer.add_scalar('dense_steps/by_phase/'+phase+'/reward_mean',
                    mean([r for r,x in self.window if x['phase']==phase]),step)
        if row['reason']!='running':
            total=episode_totals.pop(episode);success=float(row['success'])
            self.count+=1;self.episodes.append((total,success))
            history=self.task_episodes.setdefault(task,deque(maxlen=10));history.append((total,success))
            point=dict(step=step,completed_episode=self.count,task=task,**{'return':total},
                success=success,reason=row['reason'],
                rolling20_return_mean=mean([r for r,s in self.episodes]),
                rolling20_return_std=statistics.pstdev([r for r,s in self.episodes]),
                rolling20_success_rate=mean([s for r,s in self.episodes]))
            self.episode_csv.writerow(point);self.episode_file.flush()
            for k in ('return','success','rolling20_return_mean','rolling20_return_std','rolling20_success_rate'):
                self.writer.add_scalar('episodes/'+k,point[k],step)
            self.writer.add_scalar('episodes/rolling20_count',len(self.episodes),step)
            self.writer.add_scalar('episodes/by_task/'+task+'/rolling10_return',mean([r for r,s in history]),step)
            self.writer.add_scalar('episodes/by_task/'+task+'/rolling10_success',mean([s for r,s in history]),step)

    def close(self):
        self.writer.flush();self.writer.close();self.step_file.close();self.episode_file.close()


def monitor(root,output):
    output.mkdir(parents=True,exist_ok=False);started=time.time()
    before=set(root.glob('[CD]_seed_*_train_*/rollout/transitions.jsonl'))
    manifest=dict(schema='paper_dense_readonly_monitor_v1',started=started,
        source_sha256=digest(Path(__file__)),experiment_protocol_sha256=digest(root/'protocol.json'),
        initial_ppo_files=[str(f) for f in before],
        recording='Live observer of source JSONL; preexisting files explicitly placed under historical_import',
        step_window='Actual sum of recorded reward components; up to 128 most recent transitions, emitted every 32 real steps',
        episode_window='Only completed episodes; actual full return and rolling up-to-20 mean/std/success; chunk-ending partial episodes excluded',
        optimizer='Only source logger values and actual post-update critic diagnostics; no interpolation or fabricated loss points',
        recovery='Attempt streams after rollback are separate segments; never overwrite/reconnect discarded tails',
        limitation='Dense training points are not independent validation; fixed 6144-step budget does not guarantee convergence')
    write_json_atomic(output/'recording.json',manifest)
    import shutil
    shutil.copy2(Path(__file__),output/'source_snapshot.py')
    writers={};files={};native_offsets={};critic_offsets={};stopping=False
    status=dict(status='watching',started=started,series={},files=0,experiment_finished=False)
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def scan():
        paths=sorted(root.glob('[CD]_seed_*_train_*/rollout/transitions.jsonl'),key=lambda f:f.stat().st_mtime_ns)
        for path in paths:
            folder=path.parents[1];match=re.fullmatch(r'([CD]_seed_\d+)_train_\d+(_retry_\d+)?',folder.name)
            if not match or not (folder/'training.json').exists():continue
            meta=read_json_retry(folder/'training.json');key=match[1]
            if path in before:key='historical_import/'+key
            # Retries preserve original trajectories separately instead of mixing duplicate step ranges.
            if match[2]:key+='/'+folder.name
            if key not in writers:writers[key]=Series(output/key)
            series=writers[key]
            cursor=files.setdefault(str(path),dict(offset=0,count=0,episode_totals={}))
            rows,new_offset=read_complete_lines(path,cursor['offset'])
            for row in rows:
                cursor['count']+=1
                step=meta['starting_steps']+cursor['count']
                series.transition(row,step,cursor['episode_totals'])
            cursor['offset']=new_offset
            native=folder/'metrics/progress.json'
            records,offset=read_complete_lines(native,native_offsets.get(str(native),0))
            for row in records:
                step=row.get('time/total_timesteps')
                if step is None:continue
                for k,v in row.items():
                    if k.startswith('train/') and isinstance(v,(int,float)) and math.isfinite(v):
                        series.writer.add_scalar('optimizer_logged/'+k.removeprefix('train/'),v,int(step))
            native_offsets[str(native)]=offset
            critic=folder/'critic.jsonl'
            records,offset=read_complete_lines(critic,critic_offsets.get(str(critic),0))
            for row in records:
                step=row['steps']
                if 'groups' in row:
                    for group,metrics in row['groups'].items():
                        for k,v in metrics.items():
                            if isinstance(v,(int,float)) and math.isfinite(v):
                                series.writer.add_scalar('critic_actual_update/'+row['timing']+'/'+group+'/'+k,v,step)
            critic_offsets[str(critic)]=offset
            series.writer.flush()
        status['series']={k:dict(last_step=v.last_step,completed_episodes=v.count) for k,v in writers.items()}
        status['files']=len(files);status['updated']=time.time()
        write_json_atomic(output/'progress.json',status)
    try:
        while not stopping:
            scan()
            state=read_json_retry(root/'progress.json')
            if state['status'] in ('complete','failed','stopped'):
                scan();status.update(status='finished',experiment_finished=True,experiment_status=state['status']);break
            time.sleep(3)
        else:status['status']='stopped'
    finally:
        for writer in writers.values():writer.close()
        status['finished']=time.time();write_json_atomic(output/'progress.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();monitor(a.experiment,a.output)
