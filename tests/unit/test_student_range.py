import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('student_range_test', ROOT / 'scripts/calibration/calibrate_student_range.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def packet(instruction, params=(), motor=1):
    data = [255, 255, motor, len(params) + 2, instruction, *params]
    return bytes([*data, (~sum(data[2:])) & 255])


class StudentRangeTests(unittest.TestCase):
    def config(self):
        return {'teacher_port': 'teacher', 'student_port': 'student', 'custom': {'keep': True},
                'joints': [{'id': i, 'name': f'joint{i}', 'teacher_zero': 2040, 'student_zero': 2048,
                            'teacher_range': [900, 3100], 'student_range': [1000, 3000],
                            'direction': -1, 'scale': 1.2, 'verified': True} for i in m.IDS]}

    def config_bytes(self):
        return m.encoded(self.config())

    def sample(self, n, position=None):
        now = 1_000_000_000 + n * 50_000_000
        return {'positions': list(position or [1900 + 10*n] * 6), 'read_start_ns': now,
                'read_end_ns': now + 1_000_000, 'torque': [0] * 6, 'voltage': [7.2] * 6}

    def accumulator(self):
        acc = m.RangeAccumulator()
        for n in range(21):
            acc.add(self.sample(n))
        return acc

    def report(self, accumulator=None, **overrides):
        options = {'source': 'hardware_student_readonly', 'margin_ticks': 0, 'confirmed_axes': list(m.IDS)}
        options.update(overrides)
        return m.make_report(self.config_bytes(), accumulator or self.accumulator(), **options)

    def drivers(self, torque=0, model=0x0309):
        link, port, sdk = Mock(), Mock(), Mock()
        sdk.ping.return_value = (model, 0, 0)
        sdk.read1ByteTxRx.side_effect = lambda i, addr: ({40: torque, 33: 0, 62: 74}.get(addr, 32), 0, 0)
        sdk.read2ByteTxRx.side_effect = lambda i, addr: (4095 if addr == 11 else 0, 0, 0)
        sdk.ReadPos.return_value = (2048, 0, 0)
        serial_factory, port_factory, sdk_factory = Mock(return_value=link), Mock(return_value=port), Mock(return_value=sdk)
        return (serial_factory, port_factory, sdk_factory, 0), link, port, sdk

    def test_transport_allows_only_ping_read_and_valid_checksums(self):
        link = Mock()
        guard = m.ReadOnlyTransport(link)
        for frame in (packet(1), packet(2, [56, 2], 6)):
            guard.write(frame)
        self.assertEqual(link.write.call_count, 2)
        link.write.reset_mock()
        for frame in (packet(3, [40, 1]), packet(4, [42, 0]), packet(5), packet(11, [0, 8]),
                      packet(0x83, [41, 7], 0xfe), packet(2, [56, 2], 0xfe),
                      b'bad', packet(1)[:-1] + b'\0', packet(2, [56, 0]), packet(1, [0])):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                guard.write(frame)
        link.write.assert_not_called()

    def test_student_only_reads_no_motor_changes(self):
        drivers, link, port, sdk = self.drivers()
        with patch.object(m, 'load_drivers', return_value=drivers):
            bus = m.ReadOnlyStudent(self.config())
            sample = bus.sample()
            self.assertEqual(sample['positions'], [2048] * 6)
            self.assertEqual(link.port, 'student')
            self.assertFalse(link.rts)
            self.assertFalse(link.dtr)
            drivers[1].assert_called_once_with('student')
            self.assertIsInstance(port.ser, m.ReadOnlyTransport)
            bus.close()
            bus.close()
        link.close.assert_called_once()
        for name in ('WritePosEx', 'SyncWritePosEx', 'write1ByteTxRx', 'write2ByteTxRx', 'unLockEprom'):
            getattr(sdk, name).assert_not_called()

    def test_real_sdk_works_through_read_only_guard_on_an_emulated_wire(self):
        _, port_factory, sdk_factory, success = m.load_drivers()

        class EmulatedSerial:
            def __init__(self, **_):
                self.buffer, self.frames = bytearray(), []
                self.closed = False

            def open(self):
                pass

            def close(self):
                self.closed = True

            def flush(self):
                pass

            def reset_input_buffer(self):
                self.buffer.clear()

            @property
            def in_waiting(self):
                return len(self.buffer)

            def read(self, size):
                result = bytes(self.buffer[:size])
                del self.buffer[:size]
                return result

            def write(self, frame):
                self.frames.append(bytes(frame))
                memory = {3: 9, 4: 3, 11: 255, 12: 15, 21: 36, 22: 32, 57: 8, 62: 72}
                payload = [] if frame[4] == 1 else [memory.get(a, 0) for a in range(frame[5], frame[5] + frame[6])]
                response = [255, 255, frame[2], len(payload) + 2, 0, *payload]
                response.append((~sum(response[2:])) & 255)
                self.buffer.extend(response)
                return len(frame)

        with patch.object(m, 'load_drivers', return_value=(EmulatedSerial, port_factory, sdk_factory, success)):
            bus = m.ReadOnlyStudent(self.config())
            self.assertEqual(bus.sample()['positions'], [2048]*6)
            wire = bus.link
            self.assertTrue(all(frame[4] in (1, 2) for frame in wire.frames))
            before = len(wire.frames)
            with self.assertRaisesRegex(ValueError, '阻止写指令'):
                bus.sdk.write1ByteTxRx(1, 40, 1)
            self.assertEqual(len(wire.frames), before)
            bus.close()
            self.assertTrue(wire.closed)

    def test_torque_on_unknown_model_and_errors_close_without_torque_off(self):
        for torque, model in ((1, 0x0309), (0, 0x0806)):
            drivers, link, port, sdk = self.drivers(torque, model)
            with patch.object(m, 'load_drivers', return_value=drivers), self.assertRaises(ValueError):
                m.ReadOnlyStudent(self.config())
            link.close.assert_called_once()
            sdk.write1ByteTxRx.assert_not_called()
        drivers, link, _, sdk = self.drivers()
        with patch.object(m, 'load_drivers', return_value=drivers):
            bus = m.ReadOnlyStudent(self.config())
            sdk.read1ByteTxRx.side_effect = lambda i, addr: (1, 0, 0)
            with self.assertRaisesRegex(ValueError, '扭矩'):
                bus.sample()
            bus.close()
        sdk.write1ByteTxRx.assert_not_called()

    def test_extrema_are_exact_and_summary_is_detached(self):
        acc = self.accumulator()
        summary = acc.summary()
        self.assertEqual(summary['minimum'], [1900]*6)
        self.assertEqual(summary['maximum'], [2100]*6)
        self.assertEqual(summary['count'], 21)
        self.assertAlmostEqual(summary['observed_hz'], 20)
        summary['minimum'][0] = 0
        self.assertEqual(acc.minimum[0], 1900)

    def test_invalid_positions_wrap_time_torque_voltage_do_not_pollute_extrema(self):
        for field, value in (('positions', [None]*6), ('positions', [True]*6), ('positions', [-1]*6),
                             ('positions', [4096]*6), ('positions', [1]*6), ('torque', [1]*6),
                             ('voltage', [float('nan')]*6), ('voltage', [0]*6), ('read_start_ns', 0)):
            acc = self.accumulator()
            sample = self.sample(22)
            sample[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                acc.add(sample)
            self.assertEqual(acc.summary()['count'], 21)
            self.assertEqual(acc.maximum, [2100]*6)
        acc = m.RangeAccumulator()
        acc.add(self.sample(0, [4090]*6))
        with self.assertRaisesRegex(ValueError, '跨零'):
            acc.add(self.sample(1, [3]*6))
        self.assertEqual(acc.minimum, [4090]*6)

    def test_margins_and_confirmation_are_required_but_do_not_change_measurements(self):
        report = self.report(margin_ticks=20)
        self.assertTrue(report['apply_allowed'])
        self.assertEqual(report['joints'][0]['observed_range'], [1900, 2100])
        self.assertEqual(report['joints'][0]['candidate_range'], [1920, 2080])
        for options in ({'confirmed_axes': [1, 2, 3]}, {'source': 'synthetic'}, {'fault': 'disconnect'}, {'margin_ticks': 100}):
            result = self.report(**options)
            self.assertFalse(result['apply_allowed'])
            with self.assertRaises(ValueError):
                m.candidate_config(self.config_bytes(), result)
        acc = m.RangeAccumulator()
        acc.add(self.sample(0))
        self.assertFalse(self.report(acc)['apply_allowed'])

    def test_zero_must_be_in_measured_inset_interval(self):
        acc = m.RangeAccumulator()
        for i in range(21):
            acc.add(self.sample(i, [2200+i*2]*6))
        report = self.report(acc)
        self.assertFalse(report['apply_allowed'])
        self.assertTrue(any('零位' in reason for reason in report['blocking_reasons']))

    def test_save_does_not_apply_apply_changes_only_student_ranges_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp)/'robot.json'
            before = self.config_bytes()
            config_path.write_bytes(before)
            acc = self.accumulator()
            bundle = m.save_bundle(Path(tmp)/'reports', before, acc, self.report(acc))
            self.assertEqual(config_path.read_bytes(), before)
            with self.assertRaises(ValueError):
                m.apply_bundle(config_path, bundle, 'yes')
            backup = m.apply_bundle(config_path, bundle, m.APPLY_CONFIRMATION)
            self.assertEqual(backup.read_bytes(), before)
            expected = self.config()
            for j in expected['joints']:
                j['student_range'] = [1900, 2100]
                j['verified'] = False
            self.assertEqual(json.loads(config_path.read_text()), expected)
            with self.assertRaises(ValueError):
                m.apply_bundle(config_path, bundle, m.APPLY_CONFIRMATION)

    def test_config_changed_since_capture_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'robot.json'
            bundle = m.save_bundle(Path(tmp)/'reports', self.config_bytes(), self.accumulator(), self.report())
            changed = self.config()
            changed['student_port'] = 'other_student'
            path.write_bytes(m.encoded(changed))
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, '本机配置已改变'):
                m.apply_bundle(path, bundle, m.APPLY_CONFIRMATION)
            self.assertEqual(path.read_bytes(), before)

    def test_tampered_candidate_and_samples_cannot_be_applied(self):
        for kind in ('candidate', 'samples', 'extrema'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'robot.json'
                path.write_bytes(self.config_bytes())
                bundle = m.save_bundle(Path(tmp)/'reports', self.config_bytes(), self.accumulator(), self.report())
                if kind == 'candidate':
                    candidate = json.loads((bundle/'config_candidate.json').read_text())
                    candidate['joints'][0]['student_zero'] = 2000
                    (bundle/'config_candidate.json').write_bytes(m.encoded(candidate))
                elif kind == 'samples':
                    with (bundle/'samples.jsonl').open('a') as f:
                        f.write('{}\n')
                else:
                    report = json.loads((bundle/'report.json').read_text())
                    report['joints'][0]['candidate_range'] = [0, 4095]
                    (bundle/'report.json').write_bytes(m.encoded(report))
                with self.assertRaises(ValueError):
                    m.apply_bundle(path, bundle, m.APPLY_CONFIRMATION)
                self.assertEqual(path.read_bytes(), self.config_bytes())

    def test_synthetic_report_can_be_saved_but_cannot_be_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self.report(source='synthetic')
            bundle = m.save_bundle(tmp, self.config_bytes(), self.accumulator(), report)
            self.assertFalse((bundle/'config_candidate.json').exists())
            path = Path(tmp)/'robot.json'
            path.write_bytes(self.config_bytes())
            with self.assertRaises(ValueError):
                m.apply_bundle(path, bundle, m.APPLY_CONFIRMATION)

    def test_worker_simulation_and_self_test_never_open_serial(self):
        with patch.object(m, 'ReadOnlyStudent') as hardware:
            worker = m.CaptureWorker(self.config_bytes(), rate=50, simulate=True)
            worker.start()
            for _ in range(100):
                if worker.snapshot()['count']:
                    break
                worker.done.wait(.01)
            worker.stop_event.set()
            self.assertTrue(worker.done.wait(2))
            self.assertGreater(worker.snapshot()['count'], 0)
            self.assertIsNone(worker.fault)
            hardware.assert_not_called()
            with tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp)/'robot.json'
                config.write_bytes(self.config_bytes())
                with patch('builtins.print'):
                    self.assertEqual(m.main(['--config', str(config), '--output', str(Path(tmp)/'report'), '--self-test']), 0)
            hardware.assert_not_called()

    def test_worker_fault_closes_bus_and_retains_no_invalid_sample(self):
        bus = Mock()
        bus.sample.side_effect = ValueError('communication error')
        with patch.object(m, 'ReadOnlyStudent', return_value=bus):
            worker = m.CaptureWorker(self.config_bytes())
            worker.run()
        self.assertTrue(worker.done.is_set())
        self.assertEqual(worker.snapshot()['status'], 'faulted')
        self.assertIn('communication error', worker.fault)
        self.assertEqual(worker.snapshot()['count'], 0)
        bus.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
