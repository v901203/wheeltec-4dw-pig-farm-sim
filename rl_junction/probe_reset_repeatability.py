#!/usr/bin/env python3
"""Fixed-model repeatability: original reset versus additional physical settling."""
import argparse,fcntl,json,os,subprocess,sys,time,hashlib
from pathlib import Path
import numpy as np
from progress_io import write_json_atomic
from phase_junction_bc import ROOT,digest


def worker(args):
 import paper_abcd_evaluate as evaluator
 from paper_abcd_env import PaperEnv
 class ProbeEnv(PaperEnv):
  def __init__(self,*a,**kw):
   super().__init__(*a,**kw)
   self.probe=(self.output/'controller_diagnostics.jsonl').open('w',buffering=1)
   self.reset_log=(self.output/'reset_diagnostics.jsonl').open('w',buffering=1)
   original_reset=self.env.reset_case
   def checked_reset(case):
    original_reset(case)
    def snapshot():
     value=self.snapshot();value['odom_stamp']=float(self.env.odom_stamp)
     value['scan_age']=float(self.env.sim_time-self.env.scan_stamp)
     return value
    initial=snapshot();samples=[initial];stable=False
    if args.reset_mode=='stabilized':
     for _ in range(10):
      self.env._publish((0.,0.));self.env._advance(.2);samples.append(snapshot())
      if len(samples)>=3:
       tail=samples[-3:]
       poses=np.array([v['pose'] for v in tail]);zs=np.array([v['z'] for v in tail])
       tilt=np.array([[v['roll'],v['pitch']] for v in tail])
       stable=bool(np.max(np.ptp(poses[:,:2],axis=0))<.001 and np.ptp(zs)<.0005
        and np.ptp(np.unwrap(poses[:,2]))<.002 and np.max(np.ptp(tilt,axis=0))<.002
        and all(abs(v['measured'][0])<.005 and abs(v['measured'][1])<.01 for v in tail))
       if stable:break
    self.reset_log.write(json.dumps(dict(case_seed=case.seed,reset_mode=args.reset_mode,
     requested_start=list(case.start()),initial=initial,samples=samples,extra_sim_seconds=.2*(len(samples)-1),
     stability_criterion_met=stable if args.reset_mode=='stabilized' else None))+'\n')
   self.env.reset_case=checked_reset
  def context(self):
   c=self.c;t=c.tracker
   return dict(phase=self.phase,entry_phase=c.entry_phase,exit_stable_frames=c.exit_stable_frames,
    confirm_frames=c.cfg.confirm_frames,exit_speed_limit=.12 if c.exit_stable_frames>=c.cfg.confirm_frames else .07,
    yaw_tolerance=c.cfg.yaw_tolerance,centre_tolerance=c.cfg.junction_centre_tolerance,
    turn_reposition_attempts=c.turn_reposition_attempts,owned=self.owned,
    teacher_command=self.command.tolist(),pose=self.env.pose.tolist(),
    z=float(self.env.pose_z),roll=float(self.env.roll),pitch=float(self.env.pitch),
    sim_time=float(self.env.sim_time),scan_stamp=float(self.env.scan_stamp),
    odom_stamp=float(self.env.odom_stamp),pose_stamp=float(self.env.pose_stamp),
    tracker=None if t is None else dict(incoming_axis=float(t.incoming_axis),centre=t.geometry.centre.tolist()),
    diagnostics=c.diagnostics.copy())
  def step(self,action):
   before=self.context();result=super().step(action)
   self.probe.write(json.dumps(dict(episode=self.episode,step=self.steps,case_seed=self.case.seed,
    before=before,after=self.context(),info=result[4]),default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
   return result
  def close(self):
   try:super().close()
   finally:self.probe.close();self.reset_log.close()
 evaluator.PaperEnv=ProbeEnv
 from rough_demo_common import Case
 evaluator.evaluate(Path(args.anchor),Path(args.bc),Path(args.ppo),
   [Case(**c) for c in json.loads(Path(args.cases).read_text())],Path(args.output))


def main(args):
 from residual_scene import ExperimentScene,server_alive
 from torch.utils.tensorboard import SummaryWriter
 assert os.environ.get('ROS_DOMAIN_ID')=='47' and os.environ.get('IGN_PARTITION')=='4wd_env_47'
 lock=open('/tmp/4wd_residual_training47.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 old=ROOT/'logs/residual_phase/20261126/credit_study_01'
 protocol=json.loads((old/'protocol.json').read_text())
 cases=[c for c in json.loads((old/'validation_cases.json').read_text()) if c['task']=='RIGHT_RETURN']
 assert len(cases)==2
 anchor=ROOT/'logs/residual_phase/20261117/bc/model.pt'
 bc=ROOT/'logs/residual_phase/20261124/paper_abcd_01/A_seed_22_bc/model.pt'
 models={k:Path(protocol['recheck']['candidates']['original']) for k in ('baseline','stabilized')}
 pins={str(p):digest(p) for p in [anchor,bc,*models.values()]}
 out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
 write_json_atomic(out/'cases.json',cases)
 write_json_atomic(out/'protocol.json',dict(cases=cases,repeats=3,episodes=12,scene_seeds=[12345,12345,12345],
  models={k:str(v) for k,v in models.items()},pins=pins,diagnostic_source_sha256=digest(__file__),
  purpose='Same fixed original8192 model and scene seed; baseline vs extra zero-command settling; no training or sealed tests',
  reset_stability=dict(window=3,xy_spread_m=.001,z_spread_m=.0005,yaw_spread_rad=.002,tilt_spread_rad=.002,linear_speed=.005,angular_speed=.01,max_extra_seconds=2.,nonconvergence='retain and flag, do not discard episode')))
 import shutil
 shutil.copy2(__file__,out/'source_snapshot.py')
 state=dict(status='starting',completed_episodes=0,total_episodes=12,blocks=[],pid=os.getpid(),started=time.time())
 def save():state['updated']=time.time();write_json_atomic(out/'progress.json',state)
 save();scene=ExperimentScene('logs/residual_phase/20261117');child=None
 writer=SummaryWriter(str(out/'tensorboard/validation'))
 try:
  for rep in range(3):
   for arm in (('baseline','stabilized') if rep%2==0 else ('stabilized','baseline')):
    assert all(digest(p)==sha for p,sha in pins.items())
    name=f'repeat_{rep}_{arm}';state.update(stage=name,status='starting_scene');save()
    sim=scene.start('reset_repeatability_'+name+'_'+str(time.time_ns()),seed=12345)
    assert sim['world_sha256']==protocol['nominal_scene']['world_sha256']
    write_json_atomic(out/(name+'_scene.json'),sim)
    server=json.loads(scene.state.read_text())
    command=[sys.executable,'-u',__file__,'--worker','--anchor',str(anchor),'--bc',str(bc),
      '--ppo',str(models[arm]),'--reset-mode',arm,'--cases',str(out/'cases.json'),'--output',str(out/name)]
    with (out/(name+'.console.log')).open('w') as log:
     child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     state.update(status='running',child_pid=child.pid);save();start=time.monotonic()
     while child.poll() is None:
      if not server_alive(server) or time.monotonic()-start>1200:
       child.terminate()
       try:child.wait(timeout=15)
       except subprocess.TimeoutExpired:child.kill();child.wait()
       raise RuntimeError('Scene/worker unavailable; partial logs retained without silently rerunning cases')
      p=out/name/'evaluation.json'
      if p.exists():
       try:current=json.loads(p.read_text());state['completed_episodes']=2*len(state['blocks'])+len(current['episodes'])
       except json.JSONDecodeError:pass
      save();time.sleep(2)
     if child.returncode:raise RuntimeError('Evaluation failed; inspect '+str(out/(name+'.console.log')))
    result=json.loads((out/name/'evaluation.json').read_text());assert result['complete'] and len(result['episodes'])==2
    state['blocks'].append(dict(repeat=rep,arm=arm,episodes=result['episodes'],path=str(out/name)))
    state['completed_episodes']=2*len(state['blocks']);save()
    for i,r in enumerate(result['episodes']):
     for key in ('exit_offset_m','motion_sim_seconds','success','final_stationary','blocked_fraction'):
      writer.add_scalar(f'{arm}/case_{r["case"]["seed"]}/{key}',r[key],rep+1)
    writer.flush()
  assert all(digest(p)==sha for p,sha in pins.items())
  state.update(status='complete',finished=time.time());save();write_json_atomic(out/'results.json',state)
 except BaseException as exc:
  state.update(status='failed',error=repr(exc),finished=time.time());save();raise
 finally:
  if child is not None and child.poll() is None:child.terminate();child.wait(timeout=20)
  writer.flush();writer.close()
  # Stop only the experiment scene owned under domain47; never touch real robot services.
  scene.stop()

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true')
 for name in ('output','anchor','bc','ppo','cases'):p.add_argument('--'+name,required=name=='output')
 p.add_argument('--reset-mode',choices=('baseline','stabilized'),default='baseline')
 a=p.parse_args()
 if a.worker:worker(a)
 else:main(a)
