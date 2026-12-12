#!/usr/bin/env python3
"""Bounded student diagnostics. Wire-level PING/READ allowlist; never enables torque.

Reports an already-powered motor without switching it off. This is deliberately
separate from the manual range recorder, which requires torque to be off.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('readonly_student_range', ROOT / 'scripts/calibration/calibrate_student_range.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class DiagnosticBus:
    def __init__(self, config):
        guard.validate_config(config)
        serial_factory, port_factory, sdk_factory, self.success = guard.load_drivers()
        self.link = serial_factory(port=None, baudrate=1_000_000, timeout=0,
                                   write_timeout=.1, exclusive=True)
        try:
            self.link.rts = self.link.dtr = False
            self.link.port = config['student_port']
            self.link.open()
            port = port_factory(config['student_port'])
            port.ser = guard.ReadOnlyTransport(self.link)
            port.is_open = True
            port.tx_time_per_byte = .01
            port.getCurrentTime = lambda: time.monotonic() * 1000
            self.sdk = sdk_factory(port)
        except BaseException:
            self.close()
            raise

    def value(self, result):
        value, communication, error = result
        guard.ensure(communication == self.success and error == 0,
                     f'读取失败：通信码={communication}, 舵机错误={error}')
        return value

    def snapshot(self, config):
        motors = []
        for joint in config['joints']:
            i = joint['id']
            start = time.monotonic_ns()
            model = self.value(self.sdk.ping(i))
            guard.ensure(model == 0x0309, f'ID{i}型号变化：{model:#x}')
            byte = lambda a: self.value(self.sdk.read1ByteTxRx(i, a))
            word = lambda a: self.value(self.sdk.read2ByteTxRx(i, a))
            q = self.value(self.sdk.ReadPos(i))
            guard.ensure(0 <= q <= 4095, f'ID{i}读数不在模角域')
            motor = {'id': i, 'name': joint.get('name'), 'model': model,
                     'position_raw': q, 'goal_raw': word(42),
                     'mode': byte(33), 'torque': byte(40),
                     'P': byte(21), 'D': byte(22), 'I': byte(23),
                     'hardware_range_raw': [word(9), word(11)],
                     'torque_limit_raw': word(48), 'voltage_v': byte(62) / 10,
                     'temperature_c': byte(63), 'moving': byte(66),
                     'current_raw': word(69),
                     'current_amp_conversion_verified': False,
                     'configured_range_raw': joint['student_range'],
                     'read_start_ns': start, 'read_end_ns': time.monotonic_ns()}
            motors.append(motor)
        return motors

    def close(self):
        self.link.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/robot.local.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hardware', action='store_true')
    args = p.parse_args()
    guard.ensure(args.hardware, '必须显式指定 --hardware；默认不打开串口')
    config = json.loads(args.config.read_text())
    report = {'kind': 'student_readonly_diagnostic', 'motion_commands_sent': False,
              'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'student_port': config['student_port'], 'physical_grasp_verified': False}
    bus = None
    try:
        bus = DiagnosticBus(config)
        report['motors'] = bus.snapshot(config)
        report['status'] = 'read_success'
    except Exception as exc:
        report.update(status='read_failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        if bus is not None:
            bus.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'read_success' else 1


if __name__ == '__main__':
    raise SystemExit(main())
