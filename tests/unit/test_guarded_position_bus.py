import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/calibration'))
import guarded_position_bus as m
from disable_supported_torque import OffOnlyTransport,disable
from supervised_position_session import release_and_observe


def packet(motor,address,payload):
    body=bytes([motor,len(payload)+3,3,address,*payload])
    return b'\xff\xff'+body+bytes([(~sum(body))&255])


CONFIG={'student_port':'student','teacher_port':'teacher',
        'joints':[{'id':i,'student_zero':2048,'student_range':[1000,3000],'verified':True} for i in range(1,7)]}


class FakeReader:
    def __init__(self,config):
        self.success=0;self.link=Mock();self.sdk=self;self.portHandler=SimpleNamespace(ser=None)
        self.q=[2048]*6;self.goals=[0]*6;self.torques=[0]*6;self.modes=[0]*6
        self.temps=[23]*6
        self.events=[];self.closed=False;self.fail_motor=None;self.auto_enable=False
    def snapshot(self,config):return [{'mode':v,'torque':t} for v,t in zip(self.modes,self.torques)]
    def value(self,v):
        q,status,error=v
        if status or error:raise ValueError('fake read failed')
        return q
    def ReadPos(self,i):return self.q[i-1],0,0
    def read1ByteTxRx(self,i,a):return {40:self.torques[i-1],33:self.modes[i-1],62:71,63:self.temps[i-1]}[a],0,0
    def read2ByteTxRx(self,i,a):return {9:0,11:4095,42:self.goals[i-1],69:0}[a],0,0
    def write1ByteTxRx(self,i,a,v):
        self.portHandler.ser.write(packet(i,a,[v]));self.events.append(('torque',i,v))
        self.torques[i-1]=v;return 0,0
    def WritePosEx(self,i,q,speed,acc):
        self.portHandler.ser.write(packet(i,41,[acc,q&255,q>>8,0,0,speed,0]))
        self.events.append(('goal',i,q));self.goals[i-1]=q
        if self.auto_enable:self.torques[i-1]=1
        if i==self.fail_motor:return -1,0
        return 0,0
    def close(self):self.closed=True


class WireTests(unittest.TestCase):
    def test_recovery_channel_can_only_turn_off_and_never_retarget_or_enable(self):
        wire=OffOnlyTransport(Mock())
        for address,payload in [(40,[1]),(41,[5,0,8,0,0,55,0]),(21,[100])]:
            with self.assertRaises(ValueError):wire.allow_once(1,address,payload)
        wire.allow_once(1,40,[0]);wire.write(packet(1,40,[0]))
        r=FakeReader(CONFIG);r.torques=[1]*6
        result=disable(CONFIG,supported_confirmed=True,reader_factory=lambda _:r)
        self.assertTrue(result['torque_off_confirmed'])
        self.assertEqual(r.events,[('torque',i,0) for i in range(1,7)])
    def test_exact_single_use_allowlist_blocks_replay_mode_eeprom_and_broadcast(self):
        wire=m.NarrowTransport(Mock())
        wire.allow_once(2,40,[1]);p=packet(2,40,[1]);wire.write(p)
        with self.assertRaises(ValueError):wire.write(p)
        for motor,address,payload in [(254,40,[1]),(1,33,[1]),(1,21,[100]),(1,41,[5,0,16,0,0,55,0])]:
            with self.subTest(motor=motor,address=address),self.assertRaises(ValueError):wire.allow_once(motor,address,payload)
        self.assertEqual(len(wire.writes),1)

    def test_tampering_consumes_permission_and_position_payload_has_range_gate(self):
        wire=m.NarrowTransport(Mock(),[(1000,3000)]*6)
        wire.allow_once(1,40,[1])
        with self.assertRaises(ValueError):wire.write(packet(2,40,[1]))
        with self.assertRaises(ValueError):wire.write(packet(1,40,[1]))
        with self.assertRaises(ValueError):wire.allow_once(1,41,[5,10,0,0,0,55,0])


class SessionTests(unittest.TestCase):
    def test_hot_feedback_keeps_updating_without_reauthorizing_motion(self):
        bus=self.session();self.arm(bus)
        valid=bus.last_sample
        for temp in (45,50):
            self.reader.temps[1]=temp
            with self.assertRaisesRegex(ValueError,f'ID2温度{temp}'):bus.sample()
            self.assertEqual(bus.last_observed['temperature_c'][1],temp)
            self.assertIs(bus.last_sample,valid)
            with self.assertRaises(ValueError):bus.command([2048]*6)
        with self.assertRaises(ValueError):release_and_observe(bus,operator_supported=False)
        self.assertEqual(self.reader.torques,[1]*6)
        result=release_and_observe(bus,operator_supported=True)
        self.assertTrue(result['accepted'])
        self.assertEqual(bus.last_observed['torque'],[0]*6)
        self.assertEqual(bus.last_observed['temperature_c'][1],50)
        self.assertIsNotNone(bus.fault)

    def test_failed_read_does_not_republish_stale_telemetry(self):
        bus=self.session();self.arm(bus)
        with patch.object(bus,'position',side_effect=ValueError('lost')),self.assertRaises(ValueError):
            bus.sample()
        self.assertIsNone(bus.last_observed)
        with patch.object(bus,'position',side_effect=ValueError('lost')):
            result=release_and_observe(bus,operator_supported=True)
        self.assertEqual(result['torque_readback'],[0]*6)
        self.assertEqual(result['telemetry_error'],'lost')

    def test_inconsistent_release_readback_fails(self):
        bus=self.session();self.arm(bus)
        with patch.object(bus,'observe',return_value={'torque':[1]*6}),self.assertRaises(ValueError):
            release_and_observe(bus,operator_supported=True)

    def test_unloading_after_motion_requires_unchanged_scene_and_verified_home(self):
        bus=self.session();self.arm(bus)
        bus.command([2049,2048,2048,2048,2048,2048])
        with self.assertRaises(ValueError):bus.release_at_returned_supported_home(scene_unchanged=True)
        bus.command([2048]*6)
        with self.assertRaises(ValueError):bus.release_at_returned_supported_home(scene_unchanged=False)
        with patch.object(m.time,'sleep'):bus.release_at_returned_supported_home(scene_unchanged=True)
        self.assertEqual(self.reader.torques,[0]*6)

    def test_current_goal_registers_are_reused_without_waking_position_packets(self):
        bus=self.session();self.reader.goals=[2048]*6;self.reader.auto_enable=True
        self.arm(bus)
        self.assertTrue(all(e[0]=='torque' for e in self.reader.events))
        self.assertEqual(len(bus.preload_events),6)
        bus.release_supported();self.assertEqual(self.reader.torques,[0]*6)

    def test_auto_enable_firmware_is_unloaded_immediately_and_requires_explicit_path(self):
        bus=self.session();self.reader.auto_enable=True
        with patch.object(m.time,'sleep'),self.assertRaises(ValueError):bus.arm_at_supported_pose(supported_confirmed=True)
        self.assertEqual(self.reader.events,[('goal',1,2048),('torque',1,0)])
        self.assertEqual(self.reader.torques,[0]*6);bus.release_supported()
        bus=self.session();self.reader.auto_enable=True
        with patch.object(m.time,'sleep'):bus.arm_at_supported_pose(supported_confirmed=True,acknowledge_auto_enable_preload=True)
        expected=[]
        for i in range(1,7):expected.extend([('goal',i,2048),('torque',i,0)])
        self.assertEqual(self.reader.events[:12],expected)
        self.assertEqual(len(bus.preload_events),6)
        bus.release_supported();self.assertEqual(self.reader.torques,[0]*6)

    def session(self):
        self.reader=FakeReader(CONFIG)
        return m.PositionSession(copy.deepcopy(CONFIG),reader_factory=lambda _:self.reader)

    def arm(self,bus):
        with patch.object(m.time,'sleep'):bus.arm_at_supported_pose(supported_confirmed=True)

    def test_constructor_never_writes_and_closes_on_invalid_initial_mode(self):
        bus=self.session();self.assertEqual(self.reader.events,[]);bus.close()
        self.reader=FakeReader(CONFIG);self.reader.modes[1]=1
        with self.assertRaises(ValueError):m.PositionSession(CONFIG,reader_factory=lambda _:self.reader)
        self.assertTrue(self.reader.closed);self.assertEqual(self.reader.events,[])

    def test_all_six_live_goals_are_preloaded_before_any_torque_enable_and_release_verified(self):
        bus=self.session();self.arm(bus)
        self.assertEqual(self.reader.events[:6],[('goal',i,2048) for i in range(1,7)])
        self.assertEqual(self.reader.events[6:],[('torque',i,1) for i in (2,3,4,1,5,6)])
        with self.assertRaises(ValueError):bus.arm_at_supported_pose(supported_confirmed=True)
        bus.release_supported();self.assertEqual(self.reader.torques,[0]*6)

    def test_partial_motion_write_fault_latches_and_requires_support_for_release(self):
        bus=self.session();self.arm(bus);self.reader.fail_motor=2
        with self.assertRaises(ValueError):bus.command([2049,2049,2048,2048,2048,2048])
        self.assertTrue(bus.moved);self.assertIsNotNone(bus.fault)
        with self.assertRaises(ValueError):bus.command([2048]*6)
        with self.assertRaises(ValueError):bus.release_supported()
        bus.release_supported(operator_supported=True);self.assertEqual(self.reader.torques,[0]*6)

    def test_mode_change_and_stale_feedback_stop_new_commands(self):
        bus=self.session();self.arm(bus);self.reader.modes[0]=1
        count=len(self.reader.events)
        with self.assertRaises(ValueError):bus.sample()
        with self.assertRaises(ValueError):bus.command([2049,2048,2048,2048,2048,2048])
        self.assertEqual(len(self.reader.events),count)
        bus=self.session();self.arm(bus);bus.last_sample['read_end_ns']-=200_000_000
        with self.assertRaises(ValueError):bus.command([2049,2048,2048,2048,2048,2048])

    def test_joint_step_feedback_lead_and_id5_guards(self):
        q=[2048]*6
        for goal in ([2051,*q[1:]],q[:4]+[2049,2048],[999,*q[1:]]):
            with self.assertRaises(ValueError):m.validate_goal(CONFIG,q,q,q,goal)
        with self.assertRaises(ValueError):m.validate_goal(CONFIG,q,[2070,*q[1:]],q,[2071,*q[1:]])

    def test_calibrated_envelope_is_separate_from_supported_home_and_keeps_id5_fixed(self):
        home=[1800,2048,2048,2048,2048,2048];reference=[1970,*home[1:]]
        actual=[1980,*home[1:]];goal=[1982,*home[1:]]
        self.assertEqual(m.validate_goal(CONFIG,home,actual,actual,goal,envelope_reference=reference),goal)
        with self.assertRaises(ValueError):m.validate_goal(CONFIG,home,actual,actual,goal)
        with self.assertRaises(ValueError):m.validate_goal(CONFIG,home,home,home,[1800,2048,2048,2048,2049,2048],envelope_reference=reference)


if __name__=='__main__':unittest.main()
