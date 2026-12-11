import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[2]

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts/collection'/file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load('teacher_tests','record_teacher.py')
v=load('teacher_validator','validate_episode.py')

class TeacherCollectionTests(unittest.TestCase):
    def test_dual_synthetic_roundtrip(self):
        with tempfile.TemporaryDirectory() as d,patch.object(m.follow,'Bus') as bus,patch.object(m.core,'OpenCVCamera') as camera,patch('builtins.print'):
            self.assertEqual(m.main(['--noninteractive','--duration','.03','--output',d]),0)
            bus.assert_not_called();camera.assert_not_called()
            p=next(Path(d).glob('*.episode'))
            result=v.validate(p);self.assertEqual(result['errors'],[])
            self.assertFalse(result['training_eligible']);self.assertFalse(result['teacher_demo_eligible'])
            row=json.loads((p/'frames.jsonl').read_text().splitlines()[0])
            self.assertEqual(set(row['observation']['images']),{'workspace','wrist'})
            self.assertEqual(row['observation']['state_role'],'teacher')
            self.assertIsNone(row['action']);self.assertIsNone(row['student_state'])
            self.assertTrue(list((p/'images/wrist').glob('*.ppm')))

    def test_only_teacher_bus_is_constructed_no_writes(self):
        config={'teacher_port':'teacher','student_port':'student'}
        bus=Mock();bus.read_mode='sync';bus.byte.side_effect=lambda i,a:74 if a==62 else 0
        bus.positions.return_value=[2048]*6
        with ExitStack() as stack,patch.object(m.follow,'Bus',return_value=bus) as constructor:
            teacher=m.ReadOnlyTeacher(config,stack,'sync');teacher.sample()
            constructor.assert_called_once_with('teacher',1_000_000,stack)
        for method in ('torque','command','command_all'):getattr(bus,method).assert_not_called()

    def test_torque_on_aborts_without_switching_it_off(self):
        bus=Mock();bus.byte.return_value=1
        with ExitStack() as stack,patch.object(m.follow,'Bus',return_value=bus):
            teacher=m.ReadOnlyTeacher({'teacher_port':'teacher','student_port':'student'},stack,'auto')
            with self.assertRaisesRegex(RuntimeError,'扭矩已开启'):teacher.sample()
        bus.torque.assert_not_called();bus.command_all.assert_not_called()

    def test_camera_skew_and_staleness_rejected(self):
        pair=m.CameraPair({'cameras':[{'name':'workspace'},{'name':'wrist'}]},synthetic=True)
        for stale in (False,True):
            frames=pair.latest();now=time.monotonic_ns()
            frames['wrist']['arrival_ns']-=200_000_000
            with self.assertRaisesRegex(RuntimeError,'时间差|过期'):
                m.make_row(0,[2048]*6,{'teacher_read_start_ns':now,'teacher_read_end_ns':now},{},frames,{},150,250 if stale else 100)
        pair.close()

    def test_unique_id_mapping_not_old_index(self):
        cfg={'cameras':[{'name':'workspace','device_index':1,'device_unique_id':'external'},
                        {'name':'wrist','device_index':2,'device_unique_id':'hand'}]}
        inv=[{'index':0,'unique_id':'hand','name':'USB摄像头'},
             {'index':1,'unique_id':'builtin','name':'MacBook'},
             {'index':2,'unique_id':'external','name':'USB摄像头'}]
        result=m.resolve_camera_indices(cfg,inv)
        self.assertEqual([c['device_index'] for c in result['cameras']],[2,0])
        self.assertEqual(cfg['cameras'][0]['device_index'],1)
        with self.assertRaises(RuntimeError):m.resolve_camera_indices(cfg,inv[1:])

    def test_config_rejects_shared_camera(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_text(json.dumps({'cameras':[
              {'name':'workspace','device_index':1},{'name':'wrist','device_index':1}]}))
            with self.assertRaises(RuntimeError):m.load_cameras(p)

    def test_second_camera_failure_closes_first(self):
        first=Mock();first.info={}
        with patch.object(m.core,'OpenCVCamera',side_effect=[first,RuntimeError('open failed')]):
            with self.assertRaises(RuntimeError):
                m.CameraPair({'cameras':[{'name':'workspace','device_index':0},{'name':'wrist','device_index':1}]})
        first.close.assert_called_once()

    def test_hardware_demonstration_requires_interaction(self):
        with patch.object(m,'CameraPair') as pair:
            with self.assertRaises(RuntimeError):m.main(['--mode','hardware','--noninteractive'])
            pair.assert_not_called()

    def test_teacher_success_is_not_student_action_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            w=m.core.EpisodeWriter(Path(d),{'schema_version':2,'record_kind':'teacher_readonly',
                'source':'hardware_teacher_only','motion_enabled':False,'diagnostic':False})
            frame=m.core.SyntheticCamera().latest()
            w.submit({'observation':{'images':{'workspace':{'path':'images/workspace/1.ppm'}}}},frame)
            w.close('operator_stop');w.finalize('success')
            self.assertTrue(w.metadata['teacher_demo_eligible'])
            self.assertFalse(w.metadata['training_eligible'])

    def test_diagnostic_never_marked_as_teacher_demo(self):
        with tempfile.TemporaryDirectory() as d,patch('builtins.print'):
            self.assertEqual(m.main(['--diagnostic','--noninteractive','--duration','.03','--output',d]),0)
            meta=json.loads((next(Path(d).glob('*.episode'))/'metadata.json').read_text())
            self.assertFalse(meta['teacher_demo_eligible']);self.assertFalse(meta['success'])

if __name__=='__main__':unittest.main()
