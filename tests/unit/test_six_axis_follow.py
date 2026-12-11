import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'scripts' / 'teleop'
spec = importlib.util.spec_from_file_location('follow', HERE / 'six_axis_follow.py')
follow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(follow)


class ConfigurationTests(unittest.TestCase):
    def config(self):
        c = json.loads((ROOT / 'tests' / 'fixtures' / 'robot.json').read_text())
        for j in c['joints']:
            j.update(teacher_zero=2048, student_zero=2048,
                     teacher_range=[2000,2100], student_range=[2000,2100], verified=False)
        return c

    def test_preview_does_not_require_motion_verification(self):
        follow.validate(self.config(), False)

    def test_continuous_profile_cannot_bypass_unimplemented_powered_winding_guard(self):
        config = self.config()
        for j in config['joints']:
            j['verified'] = True
        config['joints'][4]['rotation_mode'] = 'continuous_modulo'
        follow.validate(config, False)
        with self.assertRaisesRegex(RuntimeError, '绕线保护'):
            follow.validate(config, True)

    def test_motion_rejects_unverified_axes(self):
        with self.assertRaises(RuntimeError):
            follow.validate(self.config(), True)

    def test_motion_reports_all_unverified_axes_and_continuous_blocker(self):
        c = self.config()
        c['joints'][4]['rotation_mode'] = 'continuous_modulo'
        with self.assertRaises(RuntimeError) as caught:
            follow.validate(c, True)
        self.assertIn('ID 1, 2, 3, 4, 5, 6 未确认方向/安全行程', str(caught.exception))
        self.assertIn('ID 5 为整圈轴', str(caught.exception))

    def test_default_config_is_project_relative_and_failure_never_opens_bus(self):
        from unittest.mock import patch
        config = self.config()
        config.update(teacher_port='teacher', student_port='student')
        with patch.object(follow.Path, 'read_text', autospec=True,
                          return_value=json.dumps(config)) as read, \
             patch.object(follow, 'Bus') as bus, patch('builtins.print'):
            with self.assertRaises(RuntimeError) as caught:
                follow.main(['--enable-motion'])
        expected = (ROOT / 'configs' / 'robot.local.json').resolve()
        self.assertEqual(read.call_args.args[0], expected)
        self.assertIn(str(expected), str(caught.exception))
        self.assertIn('--config', str(caught.exception))
        bus.assert_not_called()

    def test_motion_requires_all_verified(self):
        c = self.config()
        for j in c['joints']:
            j['verified'] = True
        follow.validate(c, True)
        c['joints'][5]['student_range'] = None
        with self.assertRaises(RuntimeError):
            follow.validate(c, True)

    def test_mapping_direction_and_scale(self):
        j = self.config()['joints'][0]
        self.assertEqual(follow.mapped(j,2058),2058)
        j.update(direction=-1,scale=0.5)
        self.assertEqual(follow.mapped(j,2058),2043)

    def test_zero_and_crossing_ranges_rejected(self):
        c = self.config()
        c['joints'][0]['teacher_zero'] = None
        with self.assertRaises(RuntimeError):
            follow.validate(c, False)
        c = self.config()
        for j in c['joints']:
            j['verified'] = True
        c['joints'][0]['student_range'] = [4000,100]
        with self.assertRaises(RuntimeError):
            follow.validate(c, True)

    def test_range_guard(self):
        follow.in_range(self.config()['joints'],[2048]*6,[2048]*6)
        with self.assertRaises(RuntimeError):
            follow.in_range(self.config()['joints'],[2048]*6,[2200]*6)


class RealtimeBusTests(unittest.TestCase):
    def run_mocked_main(self, motion, initial_teacher):
        from unittest.mock import Mock, patch
        config = ConfigurationTests().config()
        config.update(teacher_port='teacher', student_port='student')
        for j in config['joints']:
            j['verified'] = motion
            j['teacher_range'] = j['student_range'] = [1800, 2300]
        teacher, student = Mock(), Mock()
        teacher.positions.return_value = [initial_teacher]*6
        student.positions.return_value = [2048]*6
        argv = ['--duration', '.001'] + (['--enable-motion'] if motion else [])
        with patch.object(follow, 'Bus', side_effect=[teacher, student]), \
             patch.object(follow.Path, 'read_text', return_value=json.dumps(config)), \
             patch('builtins.input', return_value=''), patch('builtins.print'):
            if motion:
                with self.assertRaisesRegex(RuntimeError, '相差超过3°'):
                    follow.main(argv)
            else:
                follow.main(argv)
        student.command.assert_not_called()
        student.command_all.assert_not_called()
        student.torque.assert_not_called()

    def test_preview_exits_without_unbound_touched_or_motion_commands(self):
        self.run_mocked_main(False, 2048)

    def test_initial_alignment_failure_prevents_all_motion_commands(self):
        self.run_mocked_main(True, 2200)

    def test_six_axis_single_broadcast_packet(self):
        class Port:
            is_using = False
            def clearPort(self):
                pass
            def writePort(self, packet):
                self.packet = list(packet)
                return len(packet)
        port = Port()
        bus = follow.Bus.__new__(follow.Bus)
        bus.sdk = follow.sms_sts(port)
        bus.command_all([2048,2049,2050,2051,2052,2053],600,50)
        packet = port.packet
        self.assertEqual(packet[:7], [255,255,254,52,131,41,7])
        self.assertEqual(len(packet), 56)
        for n in range(6):
            self.assertEqual(packet[7+8*n:15+8*n],
                             [n+1,50,n,8,0,0,88,2])
        self.assertEqual(packet[-1], (~sum(packet[2:-1])) & 255)
        self.assertFalse(bus.sdk.groupSyncWrite.data_dict)

    def test_sync_read_rejects_partial_group_and_servo_error(self):
        from unittest.mock import Mock
        bus = follow.Bus.__new__(follow.Bus)
        bus.reader = Mock()
        bus.reader.txRxPacket.return_value = follow.COMM_SUCCESS
        bus.reader.last_result = False
        with self.assertRaises(RuntimeError):
            bus.sync_positions()
        bus.reader.last_result = True
        bus.reader.isAvailable.return_value = (True, 4)
        with self.assertRaises(RuntimeError):
            bus.sync_positions()

    def test_auto_fallback_only_during_probe(self):
        from unittest.mock import Mock, patch
        bus = follow.Bus.__new__(follow.Bus)
        bus.sdk, bus.link = Mock(), Mock()
        bus.sync_positions = Mock(side_effect=RuntimeError('unsupported'))
        bus.sdk.ReadPos.return_value = (2048, follow.COMM_SUCCESS, 0)
        with patch.object(follow.time, 'sleep'):
            bus.configure_read('auto')
        self.assertEqual(bus.read_mode, 'sequential')
        bus.link.reset_input_buffer.assert_called_once()
        with self.assertRaises(RuntimeError):
            bus.configure_read('sync')

    def test_main_sends_unclamped_targets_and_always_releases_torque(self):
        from unittest.mock import Mock, patch
        config = ConfigurationTests().config()
        for j in config['joints']:
            j['verified'] = True
        config.update(teacher_port='teacher', student_port='student')
        teacher, student = Mock(), Mock()
        teacher.positions.side_effect = [[2048]*6] + [[2078]*6]*20
        teacher.byte.return_value = 0
        student.positions.return_value = [2048]*6
        student.byte.side_effect = lambda i, addr: 1 if addr == 40 else 74
        student.word.side_effect = lambda i, addr: 2078 if student.command_all.called else 2048
        with patch.object(follow, 'Bus', side_effect=[teacher, student]), \
             patch.object(follow.Path, 'read_text', return_value=json.dumps(config)), \
             patch('builtins.input', return_value=''), patch('builtins.print'), \
             patch.object(follow.sys, 'argv', ['follow','--enable-motion','--duration','.03']):
            follow.main()
        student.command_all.assert_called_with([2078]*6,600,50)
        for i in follow.IDS:
            self.assertIn(((i, False),), [(c.args,) for c in student.torque.call_args_list])


if __name__ == '__main__':
    unittest.main()
