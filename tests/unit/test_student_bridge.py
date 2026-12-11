import copy
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('student_bridge', ROOT / 'apps/student_playground/student_bridge.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class FakeBus:
    def __init__(self):
        self.p=[2052,3162,2382,1585,2062,2021]
        self.enabled=[0]*6
        self.goals=list(self.p)
        self.commands=[]
        self.voltage=[7.4]*6
        self.fail_off=False
    def snapshot(self): return list(self.p),list(self.enabled),list(self.voltage)
    def byte(self,i,a): return self.enabled[i-1] if a==40 else 0
    def word(self,i,a): return {9:0,11:4095,42:self.goals[i-1],48:1000,69:0}[a]
    def position(self,i): return self.p[i-1]
    def command(self,i,p):
        self.commands.append((i,p)); self.goals[i-1]=p
    def torque(self,i,e):
        if not e and self.fail_off: raise RuntimeError('USB off')
        self.enabled[i-1]=int(e)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.config=app.load_config(ROOT/'tests'/'fixtures'/'robot.json')
        self.c=app.Controller(copy.deepcopy(self.config))
        self.c.bus=FakeBus()
        self.c.publish(connected=True)
    def arm(self,i=1):
        return self.c.execute({'action':'arm','id':i,'confirmed':True})['lease']
    def test_start_and_poll_are_readonly(self):
        self.c.tick()
        self.assertEqual(self.c.bus.commands,[])
        self.assertEqual(self.c.bus.enabled,[0]*6)
    def test_diagnosis_is_readonly(self):
        d=self.c.execute({'action':'diagnose'})['diagnostic']
        self.assertEqual(d['id'],2)
        self.assertEqual(self.c.bus.commands,[])
        self.assertEqual(self.c.bus.enabled,[0]*6)
    def test_arm_only_selected_axis(self):
        self.arm(2)
        self.assertEqual(self.c.bus.enabled,[0,1,0,0,0,0])
        self.assertEqual(self.c.bus.commands,[(2,3162)])
        self.assertEqual(self.c.envelope,[940,3200])
    def test_requires_safety_confirmation(self):
        with self.assertRaises(RuntimeError): self.c.execute({'action':'arm','id':1})
        self.assertEqual(self.c.bus.commands,[])

    def test_continuous_axis_requires_a_supported_winding_executor(self):
        self.c.config['joints'][4]['rotation_mode'] = 'continuous_modulo'
        with self.assertRaisesRegex(RuntimeError, '绕线保护'):
            self.arm(5)
        self.assertEqual(self.c.bus.commands, [])
        self.assertEqual(self.c.bus.enabled, [0]*6)
        self.arm(1)  # declaration does not silently disable other axes
        self.assertEqual(self.c.bus.enabled, [1,0,0,0,0,0])
    def test_externally_enabled_axis_blocks_arm(self):
        self.c.bus.enabled[5]=1
        with self.assertRaises(RuntimeError): self.arm()
        self.assertEqual(self.c.bus.commands,[])
    def test_voltage_blocks_arm(self):
        self.c.bus.voltage[0]=9
        with self.assertRaises(RuntimeError): self.arm()
    def test_jog_without_lease_rejected(self):
        with self.assertRaises(RuntimeError): self.c.execute({'action':'jog','direction':1})
    def test_jog_is_small_and_single_axis(self):
        lease=self.arm()
        self.c.execute({'action':'jog','direction':1,'lease':lease})
        self.assertEqual(self.c.bus.commands[-1],(1,2054))
        self.assertEqual(self.c.bus.enabled,[1,0,0,0,0,0])
    def test_configured_range_clamps_target(self):
        lease=self.arm()
        self.c.goal=self.c.envelope[1]
        self.c.bus.p[0]=self.c.goal
        self.c.execute({'action':'jog','direction':1,'lease':lease})
        self.assertEqual(self.c.goal,self.c.envelope[1])
    def test_target_lead_guard(self):
        lease=self.arm()
        self.c.goal=self.c.bus.p[0]+22
        with self.assertRaises(RuntimeError): self.c.execute({'action':'jog','direction':1,'lease':lease})
    def test_heartbeat_expiry_releases(self):
        self.arm()
        self.c.heartbeat-=1
        self.c.tick()
        self.assertIsNone(self.c.axis)
        self.assertEqual(self.c.bus.enabled,[0]*6)
    def test_no_fixed_deadline_with_live_heartbeat(self):
        self.arm()
        self.c.deadline=0  # 无固定时限，不再读取这个字段
        self.c.tick()
        self.assertEqual(self.c.axis,1)
    def test_off_failure_keeps_ownership(self):
        self.arm()
        self.c.bus.fail_off=True
        with self.assertRaisesRegex(RuntimeError,'立即断'): self.c.release('test')
        self.assertEqual(self.c.axis,1)
        with self.assertRaises(RuntimeError): self.arm(2)


if __name__=='__main__': unittest.main()
