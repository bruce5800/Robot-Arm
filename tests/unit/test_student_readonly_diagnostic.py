import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('student_diagnostic_test', ROOT / 'scripts/monitor/student_readonly_diagnostic.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class DiagnosticTests(unittest.TestCase):
    def test_enabled_motor_is_reported_without_disabling_or_retargeting(self):
        config = {'student_port': 'student', 'teacher_port': 'teacher',
                  'joints': [{'id': i, 'student_zero': 2048,
                              'student_range': [1000, 3000]} for i in range(1, 7)]}
        link, port, sdk = Mock(), Mock(), Mock()
        sdk.ping.return_value = (0x0309, 0, 0)
        sdk.ReadPos.return_value = (2048, 0, 0)
        sdk.read1ByteTxRx.side_effect = lambda i, a: ({40: 1, 62: 72}.get(a, 0), 0, 0)
        sdk.read2ByteTxRx.return_value = (1234, 0, 0)
        drivers = (Mock(return_value=link), Mock(return_value=port), Mock(return_value=sdk), 0)
        with patch.object(m.guard, 'load_drivers', return_value=drivers):
            bus = m.DiagnosticBus(config)
            result = bus.snapshot(config)
            bus.close()
        self.assertEqual([v['torque'] for v in result], [1] * 6)
        self.assertEqual([v['voltage_v'] for v in result], [7.2] * 6)
        self.assertIsInstance(port.ser, m.guard.ReadOnlyTransport)
        self.assertFalse(link.rts)
        self.assertFalse(link.dtr)
        self.assertTrue(all(call[0] in ('ping', 'ReadPos', 'read1ByteTxRx', 'read2ByteTxRx')
                            for call in sdk.method_calls))
        link.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
