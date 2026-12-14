#!/usr/bin/env python3
"""Explicit 2s powered hold at a supported pose. No changing position targets."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
from guarded_position_bus import PositionSession
from calibrate_grasp_cameras import ROOT,save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--enable-supported-hold',action='store_true')
    p.add_argument('--acknowledge-firmware-auto-enable-preload',action='store_true',
                   help='已观察到位置包自动使能的固件：每轴预置当前位置后立即关闭，再统一保持；须有支撑')
    a=p.parse_args()
    if not a.enable_supported_hold:raise ValueError('默认不使能；需显式--enable-supported-hold')
    if a.output.exists():raise ValueError('拒绝覆盖已有测试报告')
    report={'kind':'supported_current_pose_hold','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'targets_changed_after_enable':False,'motion_or_grasp_success':False,'samples':[],'torque_off_confirmed':False}
    bus=None
    try:
        bus=PositionSession(json.loads(a.config.read_text()));report['before']=bus.snapshot
        report['samples'].append(bus.arm_at_supported_pose(supported_confirmed=True,
            acknowledge_auto_enable_preload=a.acknowledge_firmware_auto_enable_preload))
        start=time.monotonic()
        while time.monotonic()-start<2.:
            tick=time.monotonic();s=bus.sample();report['samples'].append(s)
            if max(abs(q-h) for q,h in zip(s['positions'],bus.home))>12:raise ValueError('保持偏移超过12刻度，停止测试')
            time.sleep(max(0,.05-(time.monotonic()-tick)))
        report['hold_passed']=True
    except Exception as exc:report.update(hold_passed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        if bus is not None:
            try:bus.release_supported();report['torque_off_confirmed']=True
            except Exception as exc:report['release_error']=str(exc)
            report['write_packets']=bus.wire.writes;report['preload_events']=bus.preload_events;bus.close()
        save_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['samples','before','write_packets']},ensure_ascii=False,indent=2))
    return 0 if report.get('hold_passed') and report['torque_off_confirmed'] else 2


if __name__=='__main__':raise SystemExit(main())
