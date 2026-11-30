#!/usr/bin/env python3
"""Bounded AI decision -> allowlisted experiment -> paired validation -> decision.

No model-generated shell or source patch is executable. One model change supported:
existing tested CreditPolicy mask, unchanged BC/reward/runtime/safety.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics as stats
import subprocess
import sys
import time
from progress_io import write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'rl_junction'
ACTIONS=('stop','diagnostic_retest','continue_ppo','enable_credit_mask')
LIMITS=dict(max_rounds=2,steps_per_round=2048,max_training_steps=4096,max_seconds=7200,
            ai_seconds=900,worker_seconds=2400,recovery_attempts=0)
GATE=dict(min_repeats=3,repeat_offset_std_max_m=.005,repeat_time_cv_max=.10,
          offset_improvement_m=.002,task_offset_margin_m=.005,time_ratio_max=1.10,fsm_margin=.01)
SCHEMA=dict(type='object',additionalProperties=False,properties={
 'action':dict(type='string',enum=list(ACTIONS)),
 'reason_zh':dict(type='string'), 'hypothesis_zh':dict(type='string'),
 'evidence_files':dict(type='array',items=dict(type='string'))},
 required=['action','reason_zh','hypothesis_zh','evidence_files'])


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def checked_rows(rows,cases):
 if len(rows)!=len(cases) or [e.get('case') for e in rows]!=cases:raise ValueError('Missing/reordered outcomes')
 for e in rows:
  if type(e.get('success')) is not bool or type(e.get('final_stationary')) is not bool:raise ValueError('Missing physical outcome')
  if e.get('reason')=='running':raise ValueError('Unfinished outcome')
  for k in ('exit_offset_m','motion_sim_seconds','reward','fsm_correction_fraction','blocked_fraction'):
   if not finite(e.get(k)):raise ValueError('Nonfinite/missing '+k)
  if e['exit_offset_m']<0 or e['motion_sim_seconds']<=0:raise ValueError('Invalid physical metric')
 return rows


def repeatability(blocks,cases):
 """Identical frozen model/cases; never treat repeated physics as training seeds."""
 summaries=[];complete=len(blocks)>=GATE['min_repeats']
 for case in cases:
  rows=[e for b in blocks for e in b['episodes'] if e['case']==case]
  safe=len(rows)>=GATE['min_repeats'] and all(e['success'] and e['final_stationary'] for e in rows)
  offsets=[e['exit_offset_m'] for e in rows];times=[e['motion_sim_seconds'] for e in rows]
  sd=stats.stdev(offsets) if len(rows)>1 else None
  cv=stats.stdev(times)/stats.mean(times) if len(rows)>1 else None
  summaries.append(dict(case_seed=case['seed'],episodes=len(rows),safe=safe,offset_std_m=sd,time_cv=cv,
    passed=safe and sd is not None and sd<=GATE['repeat_offset_std_max_m'] and cv<=GATE['repeat_time_cv_max']))
 return dict(passed=complete and bool(summaries) and all(s['passed'] for s in summaries),cases=summaries,
             interpretation='Engineering repeatability gate, not statistical significance or convergence')


def compare(reference,candidate,cases):
 checked_rows(reference,cases);checked_rows(candidate,cases)
 pairs=[(a,b) for a,b in zip(reference,candidate) if a['success'] and b['success']]
 delta=stats.mean(b['exit_offset_m']-a['exit_offset_m'] for a,b in pairs) if pairs else None
 ratio=sum(b['motion_sim_seconds'] for a,b in pairs)/sum(a['motion_sim_seconds'] for a,b in pairs) if pairs else None
 per_task={task:stats.mean(b['exit_offset_m']-a['exit_offset_m'] for a,b in pairs if a['case']['task']==task)
           for task in {a['case']['task'] for a,b in pairs}}
 checks=dict(all_success=all(e['success'] for e in reference+candidate),
  all_stops=all(e['final_stationary'] for e in reference+candidate),
  complete_pairs=len(pairs)==len(cases),
  offset_improves=delta is not None and delta<=-GATE['offset_improvement_m'],
  task_nonregression=len(per_task)==len({c['task'] for c in cases}) and all(d<=GATE['task_offset_margin_m'] for d in per_task.values()),
  time_nonregression=ratio is not None and ratio<=GATE['time_ratio_max'],
  fsm_nonregression=stats.mean(e['fsm_correction_fraction'] for e in candidate)<=stats.mean(e['fsm_correction_fraction'] for e in reference)+GATE['fsm_margin'])
 return dict(passed=all(checks.values()),checks=checks,offset_delta_m=delta,time_ratio=ratio,task_delta_m=per_task,
             interpretation='Development screening only; one training seed, no sealed test, no causal/convergence claim')


def allowed_actions(state):
 if state.get('must_stop'):return ['stop']
 if state.get('repeatability',{}).get('passed'):
  actions=['stop','diagnostic_retest','continue_ppo']
  if not state.get('mask_enabled'):actions.append('enable_credit_mask')
  return actions
 return ['stop','diagnostic_retest']


def training_command(action,plan,parent,folder,mask_enabled=False):
 if action not in ('continue_ppo','enable_credit_mask'):raise ValueError('Not a training action')
 common=['--anchor',plan['anchor'],'--bc',plan['bc'],'--seed','22','--cases',plan['training_cases'],
         '--steps','2048','--output',str(folder)]
 if action=='enable_credit_mask' or mask_enabled:
  return [sys.executable,'-u',str(SCRIPTS/'train_actor_credit.py'),*common,'--parent',str(parent),'--mask-only','--controlled-study']
 return [sys.executable,'-u',str(SCRIPTS/'paper_abcd_train.py'),'ppo',*common,'--architecture','mlp','--resume',str(parent)]


def stop_process(child):
 if child is None or child.poll() is not None:return
 # Each worker starts its own process group. Never signal another scene/user job.
 os.killpg(child.pid,signal.SIGTERM)
 try:child.wait(timeout=15)
 except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


class Cycle:
 def __init__(self,plan,output):
  self.plan=plan;self.out=Path(output).resolve();self.child=None;self.scene=None;self.mon=None
  self.deadline=time.monotonic()+LIMITS['max_seconds'];self.writer=None
  self.state=dict(status='starting',pid=os.getpid(),started=time.time(),round=0,training_steps=0,
   rounds=[],latest=plan['parent'],mask_enabled=False,must_stop=None,production_model_changed=False)
 def save(self):
  self.state['updated']=time.time();write_json_atomic(self.out/'progress.json',self.state)
 def check(self):
  if hasattr(self,'protocol_hash') and digest(self.out/'protocol.json')!=self.protocol_hash:raise ValueError('Protocol changed')
  if time.monotonic()>=self.deadline:raise TimeoutError('Two-hour total budget reached')
  if shutil.disk_usage(self.out).free<6*1024**3:raise RuntimeError('6GB disk reserve reached')
  for name,sha in self.plan['pins'].items():
   if digest(name)!=sha:raise ValueError('Pinned source/input changed: '+name)
 def run_worker(self,command,folder,server=None):
  from residual_scene import server_alive
  self.check();self.state.update(stage=str(folder.relative_to(self.out)),status='running');self.save()
  with folder.with_suffix('.console.log').open('w') as log:
   self.child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
   start=time.monotonic();self.state['child_pid']=self.child.pid;self.save()
   try:
    while self.child.poll() is None:
     self.check()
     if time.monotonic()-start>LIMITS['worker_seconds']:raise TimeoutError('Worker stage budget reached')
     if server is not None and not server_alive(server):raise RuntimeError('Gazebo stopped; no silent case retry')
     time.sleep(2)
    if self.child.returncode:raise RuntimeError('Worker failed; preserve '+str(folder.with_suffix('.console.log')))
   except BaseException:
    stop_process(self.child);raise
 def start_scene(self,name):
  from residual_scene import ExperimentScene
  self.check()
  if self.scene is None:self.scene=ExperimentScene('logs/residual_phase/20261117')
  sim=self.scene.start('bounded_'+name+'_'+str(time.time_ns()),seed=12345)
  if sim['world_sha256']!=self.plan['world_sha256']:raise ValueError('Scene geometry changed')
  write_json_atomic(self.out/(name+'_scene.json'),sim)
  return read(self.scene.state)
 def evaluate(self,name,cases,checkpoint):
  folder=self.out/name;case_file=self.out/(name+'_cases.json');write_json_atomic(case_file,cases)
  server=self.start_scene(name)
  command=[sys.executable,'-u',str(SCRIPTS/'probe_reset_repeatability.py'),'--worker',
   '--anchor',self.plan['anchor'],'--bc',self.plan['bc'],'--ppo',str(checkpoint),
   '--reset-mode','baseline','--cases',str(case_file),'--output',str(folder)]
  self.run_worker(command,folder,server)
  data=read(folder/'evaluation.json')
  if not data.get('complete') or data['ppo_sha256']!=digest(checkpoint):raise ValueError('Incomplete/mismatched evaluation')
  checked_rows(data['episodes'],cases)
  from experiment_review import publish
  review=publish(folder,folder/'postrun_review')
  if review['issues']:raise ValueError('Evaluation integrity failure: '+str(review['issues']))
  self.state['rounds'][-1].setdefault('evaluation_paths',[]).append(str(folder/'evaluation.json'));self.save()
  return data
 def ai(self,index):
  self.check();folder=self.out/f'round_{index}_ai';folder.mkdir()
  permitted=allowed_actions(self.state);write_json_atomic(folder/'allowed_actions.json',permitted)
  write_json_atomic(folder/'schema.json',SCHEMA)
  context=dict(state=self.state,allowed_actions=permitted,limits=LIMITS,gates=GATE)
  write_json_atomic(folder/'context.json',context)
  text=f'''使用 robot-experiment-cycle 技能。使用者已授權：完成→檢查→AI分析→選擇一項修改或接續訓練→小規模驗證→再決定，最多兩輪，每輪2048步、總4096步、兩小時。
你只是唯讀決策者，實際執行由受限控制程式負責。先閱讀 {folder/'context.json'}、{self.out/'protocol.json'}。
可讀資料僅 {self.out}、{ROOT}/logs/residual_phase/20261126/right_return_probe_01、{ROOT}/logs/residual_phase/20261130/reset_repeatability_01，以及 skills/robot-experiment-cycle 與必要診斷程式。
不得讀帳密、模型權重、其他實驗原始資料或 sealed tests。protocol中的checkpoint雜湊可讀，權重不可開啟。
不得修改任何檔案、呼叫外部服務、啟動程序/訓練/模擬/其他AI。只輸出schema JSON。
allowed_actions={permitted}，必須選其中一個。
stop：停止並報告。diagnostic_retest：同一 frozen checkpoint，兩個固定右支線返回案例各三次，每次重建同種子場景，保留原reset和安全設定。目的檢驗冷啟動/上一回合接觸歷史的影響。
continue_ppo：保持架構/獎勵接續2048步。enable_credit_mask：唯一允許的模型修改，啟用既有已測試CreditPolicy動作遮罩並訓練2048步；環境/獎勵/BC/安全不變，不接受其他程式patch。
結果相反或repeatability未通過時不可選訓練；重複診斷仍不穩定應stop，不要為跑滿預算找理由。單次2048步不代表收斂，物理重複不是獨立訓練種子。若停止條件已觸發只能stop。
請用繁體中文寫reason/hypothesis，引用已存在的證據檔名。不保證修正有效，不放寬門檻，不自動部署。'''
  (folder/'prompt.txt').write_text(text)
  exe=shutil.which('codex')
  if not exe:raise RuntimeError('Codex not installed')
  command=[exe,'exec','--sandbox','read-only','--ephemeral','--json','--color','never','-C',str(ROOT),
   '--output-schema',str(folder/'schema.json'),'-o',str(folder/'decision.json'),'-']
  self.state.update(stage=f'round_{index}_ai',status='analyzing');self.save()
  with (folder/'events.jsonl').open('w') as out,(folder/'stderr.log').open('w') as err:
   self.child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=out,stderr=err,start_new_session=True,cwd=ROOT)
   try:self.child.communicate(text.encode(),timeout=min(LIMITS['ai_seconds'],max(1,self.deadline-time.monotonic())))
   except subprocess.TimeoutExpired:stop_process(self.child);raise TimeoutError('AI budget reached; no automatic re-invocation')
   if self.child.returncode:raise RuntimeError('AI failed; inspect '+str(folder/'stderr.log'))
  self.check();decision=read(folder/'decision.json')
  if set(decision)!=set(SCHEMA['required']) or decision['action'] not in permitted:raise ValueError('AI selected unavailable action or invalid response')
  return decision
 def diagnose(self,index):
  cases=self.plan['diagnostic_cases'];blocks=[]
  for rep in range(3):
   episodes=[]
   for case in cases:
    name=f'round_{index}_cold_{rep}_{case["seed"]}'
    data=self.evaluate(name,[case],self.state['latest']);episodes.extend(data['episodes'])
   blocks.append(dict(repeat=rep,episodes=episodes))
  result=repeatability(blocks,cases);write_json_atomic(self.out/f'round_{index}_repeatability.json',dict(blocks=blocks,gate=result))
  self.state['repeatability']=result
  if not result['passed']:self.state['must_stop']='Cold-start repeats still inconsistent or physically unsuccessful; no training'
  return result
 def train(self,index,action):
  if not self.state.get('repeatability',{}).get('passed'):raise ValueError('Independent repeatability gate blocks training')
  if self.state['training_steps']+2048>LIMITS['max_training_steps']:raise ValueError('Training budget exhausted')
  parent=Path(self.state['latest']);meta=read(parent.with_name('training.json'))
  if not meta.get('complete') or meta.get('checkpoint_kind')!='optimizer_boundary' or meta['model_sha256']!=digest(parent):raise ValueError('Not a verified optimizer boundary')
  cases=self.plan['validation_cases'];reference=self.evaluate(f'round_{index}_reference',cases,parent)
  if not all(e['success'] and e['final_stationary'] for e in reference['episodes']):
   self.state['must_stop']='Fresh reference physically failed; no training';return dict(passed=False,reason=self.state['must_stop'])
  folder=self.out/f'round_{index}_train';server=self.start_scene(f'round_{index}_train')
  command=training_command(action,self.plan,parent,folder,self.state['mask_enabled'])
  # Charge full budget before execution; failures cannot silently recover spent steps.
  self.state['training_steps']+=2048;self.save()
  self.run_worker(command,folder,server)
  checkpoint=folder/'final/residual_ppo.zip';new=read(checkpoint.with_name('training.json'))
  if new['steps']-meta['steps']!=2048 or not new['complete'] or digest(checkpoint)!=new['model_sha256']:raise ValueError('Invalid training budget/checkpoint')
  for line in (folder/'critic.jsonl').read_text().splitlines():
   def check_numbers(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite critic diagnostic')
    if isinstance(value,dict):
     for v in value.values():check_numbers(v)
    elif isinstance(value,list):
     for v in value:check_numbers(v)
   check_numbers(json.loads(line))
  if not list(folder.rglob('events.out.tfevents.*')) or not (folder/'metrics/progress.csv').exists() or not (folder/'metrics/progress.json').exists():raise ValueError('Training logging incomplete')
  candidate=self.evaluate(f'round_{index}_candidate',cases,checkpoint)
  gate=compare(reference['episodes'],candidate['episodes'],cases)
  write_json_atomic(self.out/f'round_{index}_validation_gate.json',gate)
  if gate['passed']:
   self.state.update(latest=str(checkpoint),mask_enabled=self.state['mask_enabled'] or action=='enable_credit_mask')
  else:self.state['must_stop']='No validated improvement; candidate retained without promotion'
  return gate
 def run(self):
  self.out.relative_to(ROOT/'logs')
  self.out.mkdir(parents=True,exist_ok=False)
  protocol=dict(self.plan,schema='bounded_experiment_cycle_v1',limits=LIMITS,gates=GATE,action_catalog=list(ACTIONS),
   authorization='User requested bounded automatic change/train/validate loop, up to2 rounds/2048 steps each',
   data_transfer='Same two authorized diagnostics, derived cycle artifacts and necessary skill/source only; no weights/credentials/sealed tests')
  write_json_atomic(self.out/'protocol.json',protocol);self.protocol_hash=digest(self.out/'protocol.json')
  snapshot=self.out/'source_snapshot';snapshot.mkdir()
  for name in self.plan['pins']:
   path=Path(name)
   if path.parent==SCRIPTS:shutil.copy2(path,snapshot/path.name)
  self.save()
  from torch.utils.tensorboard import SummaryWriter
  self.writer=SummaryWriter(str(self.out/'tensorboard/cycle'))
  handler=lambda *_:(_ for _ in ()).throw(InterruptedError('Cycle stop requested'))
  old={s:signal.signal(s,handler) for s in (signal.SIGTERM,signal.SIGINT)}
  try:
   # Existing baseline repeats already show uncertainty; use quantitative raw evidence.
   source=read(self.plan['initial_run']+'/results.json')
   blocks=[b for b in source['blocks'] if b['arm']=='baseline']
   self.state['repeatability']=repeatability(blocks,self.plan['diagnostic_cases']);self.save()
   for index in range(1,LIMITS['max_rounds']+1):
    self.check();self.state['round']=index;self.save()
    decision=self.ai(index)
    if decision.get('action') not in allowed_actions(self.state):raise ValueError('Unavailable AI action')
    entry=dict(round=index,decision=decision)
    self.state['rounds'].append(entry);self.save();action=decision['action']
    if action=='stop':self.state['must_stop']=self.state['must_stop'] or decision['reason_zh'];break
    if action=='diagnostic_retest':entry['outcome']=self.diagnose(index)
    else:entry['outcome']=self.train(index,action)
    self.writer.add_scalar('cycle/charged_training_steps',self.state['training_steps'],index)
    self.writer.add_scalar('cycle/gate_passed',float(entry['outcome']['passed']),index);self.writer.flush();self.save()
   self.state.update(status='complete',finished=time.time(),terminal_reason=self.state['must_stop'] or 'Maximum two rounds reached; no automatic extension')
   self.save();write_json_atomic(self.out/'results.json',self.state)
   lines=[self.state['terminal_reason']]
   for r in self.state['rounds']:lines.append(f"Round {r['round']}: {r['decision']['action']} — {r['decision']['reason_zh']}")
   (self.out/'summary.txt').write_text('\n'.join(lines)+'\n')
  except BaseException as exc:
   self.state.update(status='failed',error=repr(exc),finished=time.time());self.save();raise
  finally:
   stop_process(self.child)
   if self.scene is not None:self.scene.stop()
   if self.writer:self.writer.flush();self.writer.close()
   for s,h in old.items():signal.signal(s,h)


def default_plan():
 old=ROOT/'logs/residual_phase/20261126/credit_study_01';p=read(old/'protocol.json')
 run=ROOT/'logs/residual_phase/20261130/reset_repeatability_01'
 cases=read(old/'validation_cases.json')
 plan=dict(initial_run=str(run),anchor=str(ROOT/'logs/residual_phase/20261117/bc/model.pt'),
  bc=str(ROOT/'logs/residual_phase/20261124/paper_abcd_01/A_seed_22_bc/model.pt'),
  parent=p['recheck']['candidates']['original'],training_cases=str(old/'training_cases.json'),
  validation_cases=cases,diagnostic_cases=[c for c in cases if c['task']=='RIGHT_RETURN'],
  world_sha256=p['nominal_scene']['world_sha256'])
 sources=['run_bounded_experiment_cycle.py','paper_abcd_train.py','train_actor_credit.py','actor_credit.py',
  'paper_abcd_models.py','paper_abcd_env.py','paper_abcd_evaluate.py','residual_phase_env.py',
  'diagnostic_sac_env.py','probe_reset_repeatability.py','residual_scene.py','experiment_review.py']
 from phase_junction_bc import contract
 runtime=contract()
 if runtime['hashes']!=p['runtime_contract']['hashes']:raise ValueError('Original runtime contract changed')
 plan['runtime_contract']=runtime
 pins=[run/'results.json',run/'protocol.json',Path(plan['bc']).with_suffix('.json'),Path(plan['anchor']).with_suffix('.json')]+[ROOT/name for name in runtime['hashes']]+[Path(plan[k]) for k in ('anchor','bc','parent','training_cases')]+[Path(plan['parent']).with_name('training.json')]+[SCRIPTS/n for n in sources]
 plan['pins']={str(path):digest(path) for path in pins}
 if len(plan['diagnostic_cases'])!=2 or len(cases)!=8:raise ValueError('Unexpected development cases')
 return plan


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
 parser.add_argument('--allow-bounded-actions',action='store_true');a=parser.parse_args()
 if not a.allow_bounded_actions:parser.error('Requires explicit user authorization for bounded execution')
 if os.environ.get('ROS_DOMAIN_ID')!='47' or os.environ.get('IGN_PARTITION')!='4wd_env_47':parser.error('Requires isolated ROS domain47/partition47')
 with open('/tmp/4wd_residual_training47.lock','w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  Cycle(default_plan(),a.output).run()

if __name__=='__main__':main()
