import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from residual_scene import isolated_control_bridge, CONTROL_BRIDGE

class Checks(unittest.TestCase):
 def test_recovery_only_targets_isolated_control_bridge(self):
  argv=[b'/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge',CONTROL_BRIDGE.encode()]
  env=[b'ROS_DOMAIN_ID=47',b'IGN_PARTITION=4wd_env_47']
  self.assertTrue(isolated_control_bridge(argv,env))
  self.assertFalse(isolated_control_bridge(argv,[b'ROS_DOMAIN_ID=0',env[1]]))
  self.assertFalse(isolated_control_bridge(argv,[env[0],b'IGN_PARTITION=other']))
  self.assertFalse(isolated_control_bridge([argv[0],b'/scan'],env))
  self.assertFalse(isolated_control_bridge([b'/usr/bin/python3',argv[1]],env))
if __name__=='__main__':unittest.main()
