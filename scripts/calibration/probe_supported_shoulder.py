#!/usr/bin/env python3
"""One bounded joint direction probe, then retrace supported start.

Shoulder presets are 10/20/100 raw ticks; empty-gripper preset is 100 raw ticks and
must remain below a physically measured open position. ID5 never moves.
An unchanged external board view and stable six-axis
return are required for automatic torque-off after this explicitly bounded test.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from calibrate_grasp_cameras import ROOT,save_json
from guarded_position_bus import PositionSession
from audit_local_gauge import external_marker_pixels,fixed_reference_check
sys.path.insert(0,str(ROOT/'scripts/collection'))
from native_camera_pair import NativeCameraPair


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',action='store_true');p.add_argument('--small-direction-probe',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--amplitude-raw',type=int,choices=(10,20,100),default=10)
    p.add_argument('--shoulder-only',action='store_true')
    p.add_argument('--gripper-only',action='store_true')
    p.add_argument('--elbow-with-pitch',action='store_true')
    p.add_argument('--elbow-only',action='store_true')
    p.add_argument('--wait-for-start',action='store_true',help='先只读保存现场，等待本任务start.json，45秒超时不使能')
    p.add_argument('--gripper-gauge',type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--cameras',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json');a=p.parse_args()
    if not a.hardware or not a.small_direction_probe:raise ValueError('需要显式硬件及小幅方向测试入口')
    if sum([a.gripper_only,a.shoulder_only,a.elbow_with_pitch,a.elbow_only])>1:raise ValueError('方向预设不能同时选择')
    if a.amplitude_raw==100 and not (a.gripper_only or a.shoulder_only or a.elbow_with_pitch or a.elbow_only):raise ValueError('100刻度预设需明确关节方向')
    if a.gripper_only and (a.shoulder_only or not a.gripper_gauge):raise ValueError('空夹爪预设需独立选择并提供实测开口基准')
    if a.output.exists():raise ValueError('保留已有报告，请使用新输出目录')
    a.output.mkdir(parents=True);report={'kind':'supported_joint_return_probe','physical_grasp_success':False,
        'probe_joint':6 if a.gripper_only else (3 if (a.elbow_with_pitch or a.elbow_only) else 2),
        'max_requested_delta_raw':a.amplitude_raw,'wrist_pitch_compensation':not (a.shoulder_only or a.gripper_only or a.elbow_only),
        'id5_command_changed':False,'samples':[],'torque_off_confirmed':False}
    bus=None;pair=None
    def capture(name):
        frames=pair.latest();now=time.monotonic_ns()
        if any(not 0<=now-f['arrival_ns']<150_000_000 for f in frames.values()):raise ValueError('相机画面过期')
        if abs(frames['workspace']['arrival_ns']-frames['wrist']['arrival_ns'])>100_000_000:raise ValueError('双路画面时间差超限')
        folder=a.output/name;folder.mkdir()
        for n,f in frames.items():(folder/f'{n}.jpg').write_bytes(f['bytes'])
        save_json(folder/'timing.json',{n:{k:v for k,v in f.items() if k!='bytes'} for n,f in frames.items()})
        return cv2.imdecode(np.frombuffer(frames['workspace']['bytes'],np.uint8),cv2.IMREAD_COLOR)
    def sample(label):
        s=bus.sample();report['samples'].append(dict(s,label=label,goals=list(bus.goals)));return s
    def command(n,label):
        start=time.monotonic();sample(label+'_before')
        goal=list(bus.home)
        if a.gripper_only:goal[5]+=n
        elif a.elbow_with_pitch:goal[2]-=n;goal[3]+=n
        elif a.elbow_only:goal[2]-=n
        else:
            goal[1]-=n
            if not a.shoulder_only:goal[3]+=n
        bus.command(goal);sample(label+'_after');capture(label)
        time.sleep(max(0,.1-(time.monotonic()-start)))
    try:
        pair=NativeCameraPair(json.loads(a.cameras.read_text()),duration=120)
        before=capture('before');reference=external_marker_pixels(before)
        if len(reference)<4:raise ValueError('手外参考码不足，未使能')
        bus=PositionSession(json.loads(a.config.read_text()));report['before']=bus.snapshot
        if a.wait_for_start:
            save_json(a.output/'ready_to_start.json',{'torque':[v['torque'] for v in bus.snapshot],
                'motion_started':False,'timeout_s':45})
            deadline=time.monotonic()+45
            while not (a.output/'start.json').exists():
                if time.monotonic()>deadline:raise ValueError('现场启动核查超时，未使能')
                time.sleep(.05)
            if json.loads((a.output/'start.json').read_text()).get('start') is not True:raise ValueError('启动信号无效，未使能')
        if a.gripper_only:
            gauge=json.loads(a.gripper_gauge.read_text())
            if bus.position(6)+a.amplitude_raw>=gauge['open_q6']:raise ValueError('预设超出实测张开开口，未使能')
        bus.arm_at_supported_pose(supported_confirmed=True,acknowledge_auto_enable_preload=True)
        report['home_raw']=bus.home
        for n in range(2,a.amplitude_raw+1,2):command(n,f'out_{n:02d}')
        for _ in range(20):s=sample('peak_settle');time.sleep(.05)
        report['peak_raw']=s['positions'];report['peak_goals']=list(bus.goals)
        report['encoder_response_passed']=max(abs(q-g) for q,g in zip(s['positions'],bus.goals))<=3
        capture('peak')
        for n in range(a.amplitude_raw-2,-1,-2):command(n,f'back_{n:02d}')
        after=capture('returned')
        scene=fixed_reference_check(after,{},None,reference);report['scene_return_check']=scene
        bus.release_at_returned_supported_home(scene_unchanged=scene['passed'])
        report['torque_off_confirmed']=True
        report['probe_completed']=report['encoder_response_passed']
    except Exception as exc:report.update(probe_completed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        if bus is not None:
            if bus.owned:
                try:bus.release_supported();report['torque_off_confirmed']=True
                except Exception as exc:report['release_error']='可能仍保持通电；需要现场支撑/断电：'+str(exc)
            report['write_packets']=bus.wire.writes;report['preload_events']=bus.preload_events;bus.close()
        if pair is not None:pair.close()
        save_json(a.output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['samples','before','write_packets']},ensure_ascii=False,indent=2))
    return 0 if report.get('probe_completed') and report['torque_off_confirmed'] else 2


if __name__=='__main__':raise SystemExit(main())
