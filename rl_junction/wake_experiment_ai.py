#!/usr/bin/env python3
"""One terminal experiment -> one bounded read-only Codex analysis, never training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from experiment_review import watch
from progress_io import write_json_atomic

SCHEMA={
 'type':'object','additionalProperties':False,
 'properties':{
  'status':{'type':'string','enum':['analyzed','insufficient_evidence']},
  'summary_zh':{'type':'string'},
  'decision':{'type':'string','enum':['diagnose','targeted_retest','repair_infrastructure','propose_training','stop']},
  'findings':{'type':'array','items':{'type':'string'}},
  'uncertainties':{'type':'array','items':{'type':'string'}},
  'evidence_files':{'type':'array','items':{'type':'string'}},
  'next_action_zh':{'type':'string'},
  'may_execute_automatically':{'type':'boolean','enum':[False]},
 },
 'required':['status','summary_zh','decision','findings','uncertainties','evidence_files','next_action_zh','may_execute_automatically']}


def prompt(root,run):
 return f'''使用專案技能 robot-experiment-cycle，讀取 {root}/skills/robot-experiment-cycle/SKILL.md。
這是使用者授權、實驗結束後自動啟動的一次分析任務。只分析，不執行下一個實驗。
實驗目錄：{run}
先讀 postrun_review/review.json、protocol.json、progress.json，然後檢查需要的 evaluation/physics/reset/controller 診斷。
若是 reset_repeatability，按 baseline/stabilized 與案例/重複拆開，比較起始 pose/z/roll/pitch、scan/odom/pose 時戳、額外穩定時間、TURN_MAIN 位移、EXIT_MAIN 限速及成功率/偏差/耗時。
資料授權範圍僅限這兩輪：
{root}/logs/residual_phase/20261126/right_return_probe_01
{root}/logs/residual_phase/20261130/reset_repeatability_01
以及實驗技能、必要的診斷程式與正常專案指引。不讀其他實驗原始資料。
不得讀取帳密、任何模型權重、sealed_test_cases.json 或原論文封存測試結果。protocol 中可閱讀 checkpoint 雜湊及檔名，但不可開啟權重檔。
分清觀察與因果；少量重複不是獨立訓練種子，額外等待改變感測相位也可能是混雜因素。
不得修改檔案、程式、技能、模型、門檻、服務或設定；不得啟動訓練、Gazebo、背景監看或其他 AI；不得推送或部署。
不需呼叫 audit 工具寫新報告，已有 postrun_review。若證據不足請明確列出，不可補造資料。
用繁體中文提出一個具體下一步，包含目的、應固定變因與停止條件。只能提出訓練方案，不能宣稱已授權執行。
依指定 JSON schema 回覆；may_execute_automatically 必須為 false。'''


def wake(run,output,codex,wait_hours=2,ai_seconds=900):
 root=Path(__file__).resolve().parents[1];run=Path(run).resolve();output=Path(output).resolve()
 run.relative_to(root/'logs') # Only operate on this project's experiment records.
 output.mkdir(parents=True,exist_ok=True)
 with (output/'wake.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  return _wake_locked(root,run,output,codex,wait_hours,ai_seconds)


def _wake_locked(root,run,output,codex,wait_hours,ai_seconds):
 statefile=output/'status.json'
 if statefile.exists():
  previous=json.loads(statefile.read_text())
  if previous.get('invocation_started'):
   return previous # Includes failures: do not silently repeat billable calls.
 state=dict(status='waiting',run=str(run),pid=os.getpid(),started=time.time(),invocation_started=False)
 def save():state['updated']=time.time();write_json_atomic(statefile,state)
 save()
 report=watch(run,run/'postrun_review',wait_hours*3600,10)
 if report['decision'] in ('wait','watch_timeout'):
  state.update(status='watch_timeout');save();return state
 executable=shutil.which(codex)
 if executable is None:
  state.update(status='failed',error='Codex executable unavailable');save();return state
 schemafile=output/'response_schema.json';write_json_atomic(schemafile,SCHEMA)
 text=prompt(root,run);(output/'prompt.txt').write_text(text)
 command=[executable,'exec','--sandbox','read-only','--ephemeral','--json','--color','never',
          '-C',str(root),'--output-schema',str(schemafile),'-o',str(output/'analysis.json'),'-']
 state.update(status='analyzing',invocation_started=True,command=command,review_decision=report['decision']);save()
 try:
  with (output/'events.jsonl').open('w') as stdout,(output/'stderr.log').open('w') as stderr:
   child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,start_new_session=True)
   state['child_pid']=child.pid;save()
   try:child.communicate(text.encode(),timeout=ai_seconds)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    state.update(status='ai_timeout',error='Bounded AI analysis timed out; no automatic retry');save();return state
  if child.returncode:raise RuntimeError(f'Codex exited {child.returncode}; inspect stderr.log')
  analysis=json.loads((output/'analysis.json').read_text())
  if set(analysis)!=set(SCHEMA['required']) or analysis.get('may_execute_automatically') is not False:
   raise ValueError('Invalid analysis response')
  for key in ('status','decision'):
   if analysis[key] not in SCHEMA['properties'][key]['enum']:raise ValueError('Invalid '+key)
  (output/'analysis.txt').write_text(analysis['summary_zh']+'\n\n下一步：'+analysis['next_action_zh']+'\n')
  state.update(status='complete',finished=time.time(),decision=analysis['decision']);save()
 except BaseException as exc:
  state.update(status='failed',error=repr(exc),finished=time.time());save();raise
 return state


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
 p.add_argument('--output',type=Path);p.add_argument('--codex',default='codex')
 p.add_argument('--allow-ai-analysis',action='store_true',help='Operator confirms consent to send the named experiment diagnostics to OpenAI via logged-in Codex')
 p.add_argument('--max-wait-hours',type=float,default=2);p.add_argument('--ai-timeout',type=int,default=900)
 a=p.parse_args()
 if not a.allow_ai_analysis:p.error('Explicit consent is required: --allow-ai-analysis')
 if a.max_wait_hours<=0 or a.ai_timeout<=0:p.error('Budgets must be positive')
 print(json.dumps(wake(a.run,a.output or a.run/'ai_review',a.codex,a.max_wait_hours,a.ai_timeout),ensure_ascii=False))
