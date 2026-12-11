import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('gui_session_test',ROOT/'scripts/collection/teacher_session.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
v_spec=importlib.util.spec_from_file_location('gui_data_validator',ROOT/'scripts/collection/validate_episode.py')
v=importlib.util.module_from_spec(v_spec);v_spec.loader.exec_module(v)

class SessionTests(unittest.TestCase):
    def connect(self,s):s.connect({'mode':'simulate','config':'unused','cameras_config':'unused'})
    def test_preview_creates_no_episode_and_no_hardware(self):
        s=m.Session()
        with patch.object(m.r.follow,'Bus') as bus,patch.object(m.r.core,'OpenCVCamera') as camera:
            self.connect(s);s.tick();self.assertEqual(s.snapshot()['status'],'ready')
            self.assertIsNone(s.writer);bus.assert_not_called();camera.assert_not_called()
        s.disconnect();self.assertEqual(s.snapshot()['status'],'disconnected')

    def test_record_stop_save_and_validate(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s)
            s.start('pick',d,30,20,True);s.tick();s.tick();s.stop()
            self.assertEqual(s.snapshot()['status'],'review')
            p=s.label('success');self.assertFalse(s.snapshot()['history']==[])
            self.assertEqual(v.validate(p)['errors'],[])
            self.assertFalse(v.validate(p)['teacher_demo_eligible'])
            self.assertEqual(s.snapshot()['status'],'ready');s.disconnect()

    def test_unreviewed_data_blocks_new_episode(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s);s.start('pick',d,30,20,True);s.tick();s.stop()
            with self.assertRaises(RuntimeError):s.start('pick',d,30,20,True)
            s.label('discard');s.start('new',d,30,20,True);s.tick();s.disconnect()
            self.assertEqual(s.snapshot()['status'],'review');s.label('failure')

    def test_confirm_and_numeric_validation_before_writer(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s)
            for duration,rate,confirmed in ((30,20,False),(float('nan'),20,True),(30,float('inf'),True),(61,20,True)):
                with self.assertRaises((RuntimeError,ValueError)):s.start('pick',d,duration,rate,confirmed)
            self.assertEqual(list(Path(d).iterdir()),[]);s.disconnect()

    def test_fault_retains_partial_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s);s.start('pick',d,30,20,True);s.tick()
            s.fail(RuntimeError('camera lost'));self.assertTrue(s.snapshot()['aborted'])
            with self.assertRaises(RuntimeError):s.label('success')
            p=s.label('discard');self.assertEqual(p.suffix,'.discarded')
            self.assertFalse(s.connected)

    def test_duration_stops_without_automatic_label(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s);s.start('pick',d,.001,20,True)
            s.started-=1;s.tick()
            self.assertEqual(s.snapshot()['status'],'review')
            self.assertEqual(s.writer.metadata['termination_reason'],'duration_reached')
            self.assertFalse(s.writer.metadata['training_eligible']);s.disconnect()

    def test_device_close_failure_blocks_reconnect(self):
        s=m.Session();self.connect(s)
        s.pair.close=Mock(side_effect=RuntimeError('stuck'))
        s.disconnect()
        with self.assertRaisesRegex(RuntimeError,'重启'):self.connect(s)

    def test_close_during_recording_preserves_reviewable_partial(self):
        with tempfile.TemporaryDirectory() as d:
            s=m.Session();self.connect(s);s.start('pick',d,30,20,True);s.tick();s.disconnect()
            self.assertEqual(s.writer.path.suffix,'.partial')
            self.assertEqual(s.writer.metadata['status'],'pending_review')
            self.assertFalse(s.writer.metadata['training_eligible'])

if __name__=='__main__':unittest.main()
