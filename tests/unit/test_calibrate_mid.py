"""P 参数目标隔离测试；不打开 GUI 或真实串口。"""
import importlib.util
from pathlib import Path
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location(
    "calibrate_mid", Path(__file__).resolve().parents[2] / "scripts/calibration/calibrate_mid.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class PGainTests(unittest.TestCase):
    def setUp(self):
        self.app = m.MidCalibrateApp.__new__(m.MidCalibrateApp)
        self.app.ser = Mock()
        self.app.servo_list = [(1, "STS3215"), (2, "STS3215"), (3, "STS3215")]
        self.app.p_value = Mock()
        self.app.p_value.get.return_value = "23"
        self.app.p_target = Mock()
        self.app.tree = Mock()
        self.app.tree.selection.return_value = ("2",)
        self.app.p_values = {}
        self.app.p_btn = Mock()
        self.app.root = Mock()
        self.app.root.after.side_effect = lambda delay, fn: fn()
        self.app._run_operation = Mock()
        self.confirm = patch.object(m.messagebox, "askyesno", return_value=True).start()
        self.warning = patch.object(m.messagebox, "showwarning").start()
        self.write = patch.object(m, "write_p_gain", return_value=True).start()
        self.addCleanup(patch.stopall)

    def run_planned(self):
        args, kwargs = self.app._run_operation.call_args
        for sid, name in kwargs["targets"]:
            args[1](sid, name)

    def test_only_selected_servo_is_written_with_frozen_value_and_targets(self):
        self.app._start_p_adjust()
        self.assertEqual(self.app._run_operation.call_args.kwargs["targets"], [(2, "STS3215")])
        self.app.tree.selection.return_value = ("1",)
        self.app.p_value.get.return_value = "99"
        self.run_planned()
        self.write.assert_called_once_with(self.app.ser, 2, 23)
        self.assertEqual(self.app.p_values, {2: 23})
        self.assertIn("ID=2", self.confirm.call_args.args[1])

    def test_explicit_all_mode_retains_batch_write(self):
        self.app._start_p_adjust(all_servos=True)
        self.run_planned()
        self.assertEqual([call.args[1:] for call in self.write.call_args_list],
                         [(1, 23), (2, 23), (3, 23)])

    def test_no_selection_never_falls_back_to_all(self):
        self.app.tree.selection.return_value = ()
        self.app._start_p_adjust()
        self.warning.assert_called_once()
        self.app._run_operation.assert_not_called()

    def test_invalid_values_are_rejected(self):
        for value in ("-1", "256", "1.5", "abc", ""):
            with self.subTest(value=value):
                self.app.p_value.get.return_value = value
                self.app._start_p_adjust()
        self.assertEqual(self.warning.call_count, 5)
        self.confirm.assert_not_called()
        self.app._run_operation.assert_not_called()

    def test_tcl_error_is_rejected(self):
        self.app.p_value.get.side_effect = tk.TclError("invalid")
        self.app._start_p_adjust()
        self.app._run_operation.assert_not_called()

    def test_cancel_does_not_write(self):
        self.confirm.return_value = False
        self.app._start_p_adjust()
        self.app._run_operation.assert_not_called()
        self.write.assert_not_called()

    def test_failed_write_is_not_recorded(self):
        self.write.return_value = False
        self.app._start_p_adjust()
        self.run_planned()
        self.assertEqual(self.app.p_values, {})
        self.app.tree.set.assert_not_called()

    def test_selection_loads_each_servos_own_last_written_value(self):
        self.app.p_values = {1: 15, 2: 30}
        for sid, expected in (("1", 15), ("2", 30), ("3", 10)):
            self.app.tree.selection.return_value = (sid,)
            self.app._on_servo_selected()
            self.app.p_value.set.assert_called_with(expected)

    def test_scan_reads_each_discovered_servo_and_clears_stale_values(self):
        self.app.p_values = {2: 99, 7: 88}
        self.app._log = Mock()
        self.app.cal_btn = Mock()
        self.app.p_all_btn = Mock()
        self.app.scan_btn = Mock()
        self.app.close_btn = Mock()
        self.app._set_status = Mock()
        with patch.object(m, "ping_servo", side_effect=lambda ser, sid: (sid <= 3, 0x0806)), \
                patch.object(m, "read_p_gain", side_effect=[0, None, 255]) as read:
            self.app._scan_thread()
        self.assertEqual([call.args[1] for call in read.call_args_list], [1, 2, 3])
        self.assertEqual(self.app.p_values, {1: 0, 3: 255})
        rows = [call.kwargs["values"] for call in self.app.tree.insert.call_args_list]
        self.assertEqual(rows, [(1, "STS3215", 0, "扫描读取"),
                                (2, "STS3215", "未知", "读取失败"),
                                (3, "STS3215", 255, "扫描读取")])
        self.app.tree.selection.return_value = ("3",)
        self.app._on_servo_selected()
        self.app.p_value.set.assert_called_with(255)

    def test_successful_write_marks_value_as_not_read_back(self):
        self.app._record_p_write(2, 42)
        self.app.tree.set.assert_any_call("2", "P", 42)
        self.app.tree.set.assert_any_call("2", "来源", "已写入（未读回）")

    def test_boundary_values_are_allowed(self):
        for value in ("0", "255"):
            self.app.p_value.get.return_value = value
            self.app._start_p_adjust()
            self.run_planned()
            self.write.assert_called_with(self.app.ser, 2, int(value))


class ReadPGainTests(unittest.TestCase):
    def test_read_request_targets_p_register_for_one_servo(self):
        for p_val in (0, 23, 255):
            with self.subTest(p_val=p_val), patch.object(
                    m, "tx_rx_packet", return_value=(bytes([255, 255, 2, 3, 0, p_val, 0]), 0)) as tx:
                self.assertEqual(m.read_p_gain(Mock(), 2), p_val)
                self.assertEqual(tx.call_args.args[1], [0, 0, 2, 4, m.INST_READ, m.POS_P_GAIN, 1, 0])

    def test_invalid_responses_never_become_a_p_value(self):
        for packet, result in ((None, -6), (b"", 0), (bytes([255, 255, 2, 2, 0, 0]), 0),
                               (bytes([255, 255, 3, 3, 0, 42, 0]), 0),
                               (bytes([255, 255, 2, 3, 1, 42, 0]), 0),
                               (bytes([255, 255, 2, 4, 0, 42, 0]), 0),
                               (bytes([255, 255, 2, 3, 0, 42, 0]), -7)):
            with self.subTest(packet=packet, result=result), patch.object(
                    m, "tx_rx_packet", return_value=(packet, result)):
                self.assertIsNone(m.read_p_gain(Mock(), 2))


if __name__ == "__main__":
    unittest.main()
