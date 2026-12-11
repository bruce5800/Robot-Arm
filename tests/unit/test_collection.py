import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[2]
def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts/collection'/filename)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
m=load('record_test','record_episode.py')
v=load('validate_test','validate_episode.py')


class CollectionTests(unittest.TestCase):
    def writer(self,out,source='synthetic',motion=False):
        return m.EpisodeWriter(Path(out),{'source':source,'motion_enabled':motion,'max_camera_age_ms':150})

    def sample(self,rec,action=True):
        now=time.monotonic_ns()
        rec.prepare([2048]*6,[2048]*6,[2050]*6,{
            'teacher_read_start_ns':now,'teacher_read_end_ns':now,
            'student_read_start_ns':now,'student_read_end_ns':now})
        start=time.monotonic_ns()
        rec.commit([2050]*6 if action else None,start if action else None,time.monotonic_ns() if action else None)

    def test_synthetic_episode_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);r=m.Recorder(w,m.SyntheticCamera(),interactive=False)
            self.sample(r);self.sample(r)
            w.close('duration_reached');p=w.finalize('success')
            result=v.validate(p)
            self.assertEqual(result['errors'],[])
            self.assertFalse(result['training_eligible'])
            rows=[json.loads(x) for x in (p/'frames.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['action'],[2050]*6)
            self.assertEqual(rows[0]['action_delivery'],'synthetic_no_hardware')

    def test_preview_has_no_action(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d,'hardware',False)
            r=m.Recorder(w,m.SyntheticCamera(),interactive=False)
            self.sample(r,False);w.close('operator_stop');p=w.finalize('failure')
            row=json.loads((p/'frames.jsonl').read_text())
            self.assertIsNone(row['action'])
            self.assertIsNone(row['timing']['action_send_start_ns'])
            self.assertFalse(w.metadata['training_eligible'])

    def test_camera_stale_stops_before_commit(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);camera=m.SyntheticCamera();frame=camera.latest();frame['arrival_ns']-=1_000_000_000
            r=m.Recorder(w,Mock(latest=Mock(return_value=frame)),interactive=False)
            with self.assertRaisesRegex(RuntimeError,'过期'): self.sample(r)
            w.close('fault','stale');self.assertEqual(w.count,0)
            self.assertEqual(w.metadata['status'],'aborted')
            with self.assertRaises(RuntimeError):w.finalize('success')

    def test_disk_failure_and_aborted_not_eligible(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);w.error='disk full'
            with self.assertRaisesRegex(RuntimeError,'写入失败'):w.check()
            # End worker cleanly for this injected error.
            w.queue.put(None);w.close('fault')
            self.assertEqual(w.metadata['status'],'aborted')
            self.assertFalse(w.metadata['training_eligible'])

    def test_discard_preserves_data_but_excludes_training(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);self.sample(m.Recorder(w,m.SyntheticCamera(),interactive=False))
            w.close('operator_stop');p=w.finalize('discard')
            self.assertEqual(p.suffix,'.discarded')
            self.assertTrue((p/'frames.jsonl').exists())
            self.assertFalse(w.metadata['training_eligible'])

    def test_fault_releases_all_motors(self):
        config=json.loads((ROOT/'tests/fixtures/robot.json').read_text())
        teacher,student=Mock(),Mock()
        teacher.positions.return_value=[j['teacher_zero'] for j in config['joints']]
        student.positions.return_value=[j['student_zero'] for j in config['joints']]
        student.word.side_effect=lambda i,a: config['joints'][i-1]['student_zero']
        recorder=Mock();recorder.prepare.side_effect=RuntimeError('camera stale')
        with patch.object(m.follow,'Bus',side_effect=[teacher,student]),patch.object(m.follow.Path,'read_text',return_value=json.dumps(config)),patch('builtins.input',return_value=''),patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'camera stale'):
                m.follow.main(['--enable-motion','--duration','1'],recorder)
        student.command_all.assert_not_called()
        for i in m.follow.IDS:self.assertIn(((i,False),{}),[(c.args,c.kwargs) for c in student.torque.call_args_list])

    def test_hardware_noninteractive_rejected_before_devices(self):
        with patch.object(m,'OpenCVCamera') as camera:
            with self.assertRaises(RuntimeError):
                m.main(['--mode','hardware','--noninteractive','--camera-index','1','--task','test'])
            camera.assert_not_called()

    def test_camera_path_escape_detected(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);self.sample(m.Recorder(w,m.SyntheticCamera(),interactive=False))
            w.close('duration');p=w.finalize('success')
            row=json.loads((p/'frames.jsonl').read_text());row['observation']['images']['workspace']['path']='../outside.jpg'
            (p/'frames.jsonl').write_text(json.dumps(row)+'\n')
            self.assertTrue(any('逃逸' in x for x in v.validate(p)['errors']))

    def test_queue_overflow_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            w=self.writer(d);original=w.queue
            blocked=Mock();blocked.put_nowait.side_effect=m.queue.Full
            w.queue=blocked
            try:
                with self.assertRaisesRegex(RuntimeError,'队列已满'):
                    self.sample(m.Recorder(w,m.SyntheticCamera(),interactive=False))
            finally:
                w.queue=original;w.close('fault','queue overflow')
            self.assertEqual(w.metadata['status'],'aborted')

    def test_noninteractive_cli_uses_no_real_devices(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m,'OpenCVCamera') as camera, patch.object(m.follow,'Bus') as bus, patch('builtins.print'):
            self.assertEqual(m.main(['--task','offline','--duration','.01','--noninteractive','--output',d]),0)
            camera.assert_not_called();bus.assert_not_called()
            p=next(Path(d).glob('*.episode'))
            self.assertEqual(v.validate(p)['errors'],[])
            self.assertFalse(v.validate(p)['training_eligible'])

    def test_release_failure_cannot_be_saved_as_normal_stop(self):
        config=json.loads((ROOT/'tests/fixtures/robot.json').read_text())
        teacher,student=Mock(),Mock()
        teacher.positions.return_value=[j['teacher_zero'] for j in config['joints']]
        student.positions.return_value=[j['student_zero'] for j in config['joints']]
        student.word.side_effect=lambda i,a:config['joints'][i-1]['student_zero']
        def torque(i,enable):
            if i==2 and not enable:raise RuntimeError('USB failure')
        student.torque.side_effect=torque
        recorder=Mock();recorder.prepare.side_effect=m.EpisodeStop('operator_stop')
        with patch.object(m.follow,'Bus',side_effect=[teacher,student]),patch.object(m.follow.Path,'read_text',return_value=json.dumps(config)),patch('builtins.input',return_value=''),patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'卸力未确认'):
                m.follow.main(['--enable-motion','--duration','1'],recorder)
        for i in m.follow.IDS:self.assertIn(((i,False),{}),[(c.args,c.kwargs) for c in student.torque.call_args_list])

if __name__=='__main__':unittest.main()
