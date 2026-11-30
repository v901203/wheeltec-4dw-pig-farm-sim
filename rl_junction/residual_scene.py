"""Own only experiment servers; embed robot at startup to avoid GPU respawn bug."""
import json,os,signal,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
from residual_dynamics import robot_variant
from phase_junction_bc import digest

CONTROL_BRIDGE='/world/pig_pen_16units_world/control@ros_gz_interfaces/srv/ControlWorld'
SENSOR_BRIDGE='/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan'

def isolated_control_bridge(argv,variables):
 return bool(argv and argv[0].endswith(b'/parameter_bridge') and CONTROL_BRIDGE.encode() in argv
  and b'ROS_DOMAIN_ID=47' in variables and b'IGN_PARTITION=4wd_env_47' in variables)

def isolated_training_bridge(argv,variables):
 return bool(argv and argv[0].endswith(b'/parameter_bridge')
  and (CONTROL_BRIDGE.encode() in argv or SENSOR_BRIDGE.encode() in argv)
  and b'ROS_DOMAIN_ID=47' in variables and b'IGN_PARTITION=4wd_env_47' in variables)

def server_alive(data):
 try:
  proc=Path('/proc')/str(data['pid'])
  state=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()
  if state[0]=='Z':return False
  if data.get('start_ticks') and state[19]!=str(data['start_ticks']):return False
  cmd=proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
  return data['world'] in cmd and 'gazebo' in cmd
 except (FileNotFoundError,ProcessLookupError):return False

class ExperimentScene:
 def __init__(self,root):
  self.root=Path(root).resolve();self.state=self.root/'server_state.json'
  self.world=self.root/'scene/training.world';self.robot=self.root/'scene/training.urdf'
 def restart_transport(self,folder,env):
  """Rebuild only domain47's control transport after replacing its server.

  Never replay a timed-out multi_step: its execution status is unknown.
  The caller starts a new episode from a saved optimizer boundary instead.
  """
  if env.get('ROS_DOMAIN_ID')!='47' or env.get('IGN_PARTITION')!='4wd_env_47':
   raise RuntimeError('Transport recovery requires isolated domain47')
  service=CONTROL_BRIDGE
  for entry in Path('/proc').iterdir():
   if not entry.name.isdigit():continue
   try:
    argv=entry.joinpath('cmdline').read_bytes().split(b'\0')
    if not argv or not argv[0].endswith(b'/parameter_bridge'):continue
    variables=entry.joinpath('environ').read_bytes().split(b'\0')
    if not isolated_training_bridge(argv,variables):continue
    os.kill(int(entry.name),signal.SIGTERM)
   except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  bridge=Path('/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge')
  with (folder/'transport.log').open('w') as log:
   proc=subprocess.Popen([str(bridge),service,
    '/world/pig_pen_16units_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',
    '/world/pig_pen_16units_world/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
    SENSOR_BRIDGE,'/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
    '/model/wheeltec_mini/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
    '--ros-args','-r','__node:=residual_scene_transport',
    '-r','/world/pig_pen_16units_world/clock:=/clock',
    '-r','/model/wheeltec_mini/odometry:=/odom'],
    env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  return proc.pid
 def stop(self):
  if not self.state.exists():return
  data=json.loads(self.state.read_text());pid=data['pid'];proc=Path(f'/proc/{pid}/cmdline')
  if proc.exists() and proc.read_bytes():
   cmd=proc.read_bytes().replace(b'\0',b' ').decode()
   if data['world'] not in cmd or 'gazebo' not in cmd:raise RuntimeError('Refusing to stop unrelated PID')
   if not server_alive(data):raise RuntimeError('Refusing to stop unrelated/recycled PID')
   group=os.getpgid(pid)
   send=lambda sig:os.killpg(group,sig) if group==pid else os.kill(pid,sig)
   send(signal.SIGTERM)
   for _ in range(30):
    if not server_alive(data):break
    time.sleep(.1)
   if server_alive(data):send(signal.SIGKILL)
  self.state.unlink()
 def start(self,name,friction=1.,payload_kg=0.,seed=None):
  self.stop();folder=self.root/'scenes'/name;folder.mkdir(parents=True,exist_ok=False)
  variant=robot_variant(self.robot,folder/'robot.urdf',friction,payload_kg)
  converted=subprocess.run(['ign','sdf','-p',variant['path']],capture_output=True,text=True,check=True)
  model=ET.fromstring(converted.stdout).find('model');model.set('name','wheeltec_mini')
  pose=ET.SubElement(model,'pose');pose.text='0 -11.3 0.17 0 0 1.5707963267948966'
  tree=ET.parse(self.world);tree.find('world').append(model);world=folder/'world.sdf';tree.write(world,encoding='utf-8',xml_declaration=True)
  env=os.environ.copy();env.update(DISPLAY=':1',XAUTHORITY='/run/user/1000/gdm/Xauthority',IGN_PARTITION='4wd_env_47',GZ_PARTITION='4wd_env_47')
  resources=str(self.root.parents[2]/'worlds')+':'+str(self.root.parents[2]/'pig_model/models')+':'+str(self.root.parents[2])
  env['IGN_GAZEBO_RESOURCE_PATH']=resources;env['GZ_SIM_RESOURCE_PATH']=resources
  with (folder/'server.log').open('w') as log:proc=subprocess.Popen(['ign','gazebo','-s','-r',str(world)],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  try:ticks=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
  except FileNotFoundError as exc:raise RuntimeError('Gazebo exited during startup') from exc
  self.state.write_text(json.dumps(dict(pid=proc.pid,start_ticks=ticks,world=str(world),variant=variant),indent=2)+'\n')
  # Service readiness is checked, never inferred from a fixed sleep.
  deadline=time.monotonic()+90
  while time.monotonic()<deadline:
   if proc.poll() is not None:raise RuntimeError('Gazebo exited; see '+str(folder/'server.log'))
   request='pause: true'+('' if seed is None else f', seed: {int(seed)}')
   check=subprocess.run(['ign','service','-s','/world/pig_pen_16units_world/control','--reqtype','ignition.msgs.WorldControl','--reptype','ignition.msgs.Boolean','--timeout','1000','--req',request],capture_output=True,text=True,env=env,timeout=4)
   if 'data: true' in check.stdout:
    transport_pid=self.restart_transport(folder,env)
    variant.update(world=str(world),world_sha256=digest(world),world_control_seed_requested=seed,
     transport_pid=transport_pid);return variant
   time.sleep(.5)
  raise RuntimeError('Experiment scene did not become ready')
