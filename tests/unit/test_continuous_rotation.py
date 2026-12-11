import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('circular_calibration_test', ROOT/'scripts/calibration/calibrate_student_range.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
r = m.rotation


class RotationTests(unittest.TestCase):
    def add_offset(self, tracker, offset, step):
        tracker.add((1000 + offset) % 4096, step * 50_000_000)

    def test_wrap_is_small_signed_motion_not_an_endpoint(self):
        t = r.RotationTracker()
        t.add(4090, 0)
        t.add(5, 50_000_000)
        t.add(20, 100_000_000)
        self.assertEqual(t.offset, 26)
        self.assertEqual(t.wrap_events, 1)
        t = r.RotationTracker()
        t.add(9, 0)
        t.add(4080, 50_000_000)
        self.assertEqual(t.offset, -25)
        self.assertFalse(t.summary()['reference_is_physical_unwound_verified'])
        self.assertEqual(r.shortest_delta(34, 4079), -51)

    def test_one_full_turn_allowed_more_than_one_net_turn_latches_fault(self):
        t = r.RotationTracker()
        for i in range(17):
            self.add_offset(t, i * 256, i)
        self.assertEqual(t.offset, 4096)
        self.assertEqual(t.summary()['offset_degrees'], 360)
        self.assertTrue(t.summary()['warning'])
        with self.assertRaisesRegex(ValueError, '净绕线'):
            self.add_offset(t, 4097, 17)
        with self.assertRaisesRegex(ValueError, '已失效'):
            self.add_offset(t, 4000, 18)

    def test_directional_guard_catches_two_turns_from_positive_to_negative(self):
        t = r.RotationTracker()
        for i in range(17):
            self.add_offset(t, i * 256, i)
        # Unwind exactly one turn back to initial reference, still allowed.
        for i in range(1, 17):
            self.add_offset(t, 4096 - i * 256, 16 + i)
        self.assertEqual(t.offset, 0)
        # Further negative motion is >1 turn in the same direction, though net is small.
        with self.assertRaisesRegex(ValueError, '连续同方向'):
            self.add_offset(t, -1, 33)

    def test_reversing_does_not_erase_net_winding_or_reset_on_jitter(self):
        t = r.RotationTracker()
        self.add_offset(t, 0, 0)
        offset, step = 0, 0
        with self.assertRaisesRegex(ValueError, '净绕线'):
            for _ in range(30):
                step += 1
                offset += 256
                self.add_offset(t, offset, step)
                step += 1
                offset -= 64  # real reversal resets direction but must not erase net winding
                self.add_offset(t, offset, step)
        t = r.RotationTracker()
        self.add_offset(t, 0, 0)
        self.add_offset(t, 400, 1)
        self.add_offset(t, 390, 2)  # tiny jitter is not a new directional budget
        self.assertEqual(t.direction, 1)
        self.assertEqual(t.directional_excursion, 400)

    def test_unknown_half_turn_fast_jump_and_time_gap_fail_closed(self):
        for raw, timestamp in ((2048, 50_000_000), (513, 50_000_000), (1, 251_000_000), (1, 0)):
            t = r.RotationTracker()
            t.add(0, 0)
            with self.subTest(raw=raw, timestamp=timestamp), self.assertRaises(ValueError):
                t.add(raw, timestamp)
            self.assertIsNotNone(t.fault)


class ReprocessingTests(unittest.TestCase):
    def config(self):
        return {'teacher_port': 'teacher', 'student_port': 'student', 'custom': 'keep',
                'joints': [{'id': i, 'student_zero': 2048, 'teacher_zero': 2048,
                            'direction': 1, 'scale': 1, 'teacher_range': [1000, 3000],
                            'student_range': [1000, 3000], 'verified': True} for i in m.IDS]}

    def sample(self, index, circular=True):
        positions = [1900 + index * 10] * 6
        positions[4] = (4090 + index * 12) % 4096 if circular else (1900 - index * 90 if index < 20 else 9)
        now = 1_000_000_000 + index * 50_000_000
        return {'positions': positions, 'read_start_ns': now, 'read_end_ns': now + 1_000_000,
                'torque': [0]*6, 'voltage': [7.2]*6}

    def legacy_bundle(self, root, confirmed=None):
        config = m.encoded(self.config())
        acc = m.RangeAccumulator()
        for i in range(21):
            acc.add(self.sample(i, circular=False))
        report = m.make_report(config, acc, source='hardware_student_readonly', margin_ticks=0,
                               confirmed_axes=list(m.IDS) if confirmed is None else confirmed,
                               fault='ID5出现跨零/大幅跳变：9→4080；停止，不将跨零区间当作线性范围')
        report['schema_version'] = 1
        report.pop('continuous_id5')
        report['summary'].pop('id5_rotation')
        return m.save_bundle(root, config, acc, report)

    def test_only_id5_wrap_is_accepted_other_axes_keep_normal_guards(self):
        acc = m.RangeAccumulator(continuous_id5=True)
        for i in range(21):
            acc.add(self.sample(i))
        self.assertEqual(acc.rotation.wrap_events, 1)
        report = m.make_report(m.encoded(self.config()), acc, source='hardware_student_readonly',
                               margin_ticks=10, confirmed_axes=list(m.IDS))
        self.assertTrue(report['apply_allowed'])
        self.assertEqual(report['joints'][0]['candidate_range'], [1910, 2090])
        self.assertEqual(report['joints'][4]['candidate_range'], [0, 4095])
        self.assertEqual(report['joints'][4]['rotation_mode'], 'continuous_modulo')
        self.assertIn('operator_declared', report['joints'][4]['range_basis'])
        bad = self.sample(22)
        bad['positions'][0] = 0
        with self.assertRaisesRegex(ValueError, 'ID1'):
            acc.add(bad)

    def test_reprocess_preserves_original_failure_and_missing_confirmations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.legacy_bundle(root/'original', confirmed=[1, 2, 3])
            before = {path.name: path.read_bytes() for path in original.iterdir()}
            new = m.reprocess_legacy_id5_wrap(original, root/'derived')
            report = json.loads((new/'report.json').read_text())
            self.assertFalse(report['apply_allowed'])
            self.assertEqual(report['confirmed_axes'], [1, 2, 3])
            self.assertEqual(report['status'], 'reprocessed_prefix')
            self.assertEqual(report['reprocessing']['original_acquisition_status'], 'faulted')
            self.assertTrue(report['reprocessing']['excluded_terminal_rejected_sample'])
            self.assertEqual(before, {path.name: path.read_bytes() for path in original.iterdir()})
            self.assertFalse((new/'config_candidate.json').exists())

    def test_reprocessed_candidate_can_be_reviewed_and_explicitly_applied_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.legacy_bundle(root/'original')
            new = m.reprocess_legacy_id5_wrap(original, root/'derived')
            before, accumulator, report = m.read_bundle(new)
            self.assertTrue(report['apply_allowed'])
            self.assertTrue(accumulator.continuous_id5)
            path = root/'robot.json'
            path.write_bytes(before)
            backup = m.apply_bundle(path, new, m.APPLY_CONFIRMATION)
            self.assertEqual(backup.read_bytes(), before)
            config = json.loads(path.read_text())
            self.assertEqual(config['joints'][4]['student_range'], [0, 4095])
            self.assertTrue(config['joints'][4]['rotation_policy']['requires_manual_unwound_reference'])
            self.assertFalse(config['joints'][4]['rotation_policy']['powered_cross_zero_execution_verified'])
            self.assertTrue(all(j['verified'] is False for j in config['joints']))
            self.assertEqual(config['joints'][0]['student_range'], [1900, 2100])

    def test_other_faults_tampering_and_invalid_terminal_steps_are_not_reclassified(self):
        for fault in ('通信错误', 'ID4出现跨零/大幅跳变：9→4080；停止，不将跨零区间当作线性范围',
                      'ID5出现跨零/大幅跳变：1900→4000；停止，不将跨零区间当作线性范围'):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                original = self.legacy_bundle(root/'original')
                report = json.loads((original/'report.json').read_text())
                report['error'] = fault
                (original/'report.json').write_bytes(m.encoded(report))
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    m.reprocess_legacy_id5_wrap(original, root/'derived')


if __name__ == '__main__':
    unittest.main()
