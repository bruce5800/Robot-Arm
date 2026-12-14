#!/usr/bin/env python3
"""Supervised, bounded position session with fresh camera/encoder IPC.

Starts READ ONLY. The explicit arm command holds the live pose. No automatic
torque-off after the operator withdraws support. All retargeting uses the
existing narrow writer, range, winding, step and feedback-lead guards.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from calibrate_grasp_cameras import ROOT,save_json
from guarded_position_bus import PositionSession,ensure
sys.path.insert(0,str(ROOT/'scripts/collection'))
from native_camera_pair import NativeCameraPair


def atomic(path,value):
    temp=path.with_suffix('.tmp');save_json(temp,value);temp.replace(path)


def release_and_observe(bus,*,operator_supported):
    ensure(operator_supported is True,'卸力需要新的现场支撑确认')
    bus.release_supported(operator_supported=True)
    torque=[bus.byte(i,40) for i in range(1,7)]
    ensure(torque==[0]*6,'六轴扭矩关闭未核实')
    result={'torque_readback':torque,'accepted':True}
    try:
        observed=bus.observe()
    except Exception as exc:
        result['telemetry_error']=str(exc)
    else:
        ensure(observed['torque']==torque,'卸力后扭矩读回发生变化')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',action='store_true');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--cameras',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json')
    p.add_argument('--duration-seconds',type=int,choices=(560,1160,1760),default=560,
                   help='有界现场监控时长；相机多保留40秒用于会话结束处置')
    a=p.parse_args();ensure(a.hardware,'需要显式硬件入口');ensure(not a.output.exists(),'保留旧会话')
    a.output.mkdir(parents=True);(a.output/'commands').mkdir();(a.output/'frames').mkdir()
    pair=None;bus=None;last_command=None;status='readonly';fault=None;seen=set();frame_paths={};frame_times={}
    try:
        pair=NativeCameraPair(json.loads(a.cameras.read_text()),duration=a.duration_seconds+40)
        bus=PositionSession(json.loads(a.config.read_text()))
        atomic(a.output/'before.json',bus.snapshot)
        started=time.monotonic()
        with (a.output/'history.jsonl').open('a',buffering=1) as history:
            while time.monotonic()-started<a.duration_seconds:
                tick=time.monotonic()
                try:s=bus.sample()
                except Exception as exc:
                    fault=str(exc);status='fault_holding_last_goal' if bus.owned else 'fault_readonly';s=bus.last_observed
                try:
                    frames=pair.latest();now=time.monotonic_ns()
                    ensure(all(0<=now-f['arrival_ns']<150_000_000 for f in frames.values()),'相机帧过期')
                    ensure(abs(frames['workspace']['arrival_ns']-frames['wrist']['arrival_ns'])<100_000_000,'双相机不同步')
                    for name,f in frames.items():
                        dest=a.output/'frames'/f'{name}_{f["sequence"]:06d}.jpg'
                        if not dest.exists():dest.write_bytes(f['bytes'])
                        frame_paths[name]=str(dest);frame_times[name]=f['arrival_ns']
                except Exception as exc:fault=str(exc);status='fault_holding_last_goal' if bus.armed else 'fault_readonly'
                for file in sorted((a.output/'commands').glob('*.json')):
                    if file.name in seen:continue
                    seen.add(file.name);result={'name':file.name,'accepted':False}
                    try:
                        command=json.loads(file.read_text());now=time.monotonic_ns()
                        ensure(0<=now-command['created_ns']<2_000_000_000,'控制请求已过期')
                        action=command['action'];result['action']=action
                        if action=='arm':
                            ensure(fault is None and command.get('operator_supported_confirmed') is True,'使能前需要当前支撑确认且没有故障')
                            s=bus.arm_at_supported_pose(supported_confirmed=True,acknowledge_auto_enable_preload=True)
                            status='holding_current_pose'
                        elif action=='move':
                            ensure(fault is None,'故障后禁止新目标')
                            ensure(0<=now-command['based_on_ns']<200_000_000,'控制反馈配对已过期')
                            ensure(all(0<=now-v<150_000_000 for v in frame_times.values()),'控制相机帧已过期')
                            s=bus.sample();bus.command(command['goal']);status='moving_bounded'
                        elif action=='release':
                            result.update(release_and_observe(bus,operator_supported=command.get('operator_supported_confirmed')))
                            status='torque_off_verified';last_command=result
                            state={'status':status,'fault':fault,'sample':bus.last_observed,'goals':bus.goals,
                                   'home':bus.home,'armed':False,'last_command':result,'heartbeat_ns':time.monotonic_ns(),
                                   'frame_paths':frame_paths,'frame_times':frame_times}
                            atomic(a.output/'state.json',state);history.write(json.dumps(state,ensure_ascii=False)+'\n')
                            atomic(a.output/'last_command.json',result)
                            return 0
                        elif action=='close_readonly':
                            ensure(not bus.owned,'仍可能通电，不能按只读会话结束')
                            return 0
                        else:raise ValueError('未知控制动作')
                        result['accepted']=True
                    except Exception as exc:
                        result['error']=str(exc)
                        if bus.fault or bus.owned and not bus.armed or result.get('action')=='release':
                            fault=bus.fault or str(exc);s=bus.last_observed
                            status='fault_holding_last_goal' if bus.owned else 'fault_readonly'
                    last_command=result;atomic(a.output/'last_command.json',result)
                state={'status':status,'fault':fault,'sample':s,'goals':bus.goals,'home':bus.home,
                       'armed':bus.armed,'frame_paths':frame_paths,'frame_times':frame_times,
                       'last_command':last_command,'heartbeat_ns':time.monotonic_ns()}
                atomic(a.output/'state.json',state);history.write(json.dumps(state,ensure_ascii=False)+'\n')
                time.sleep(max(0,.08-(time.monotonic()-tick)))
            fault=f'会话达到{a.duration_seconds}秒预算；保持原目标，需要支撑或断电后关闭扭矩'
    except BaseException as exc:fault=f'{type(exc).__name__}: {exc}'
    finally:
        if bus is not None:
            off=not bus.owned and (status=='torque_off_verified' or
                (bus.last_observed is not None and bus.last_observed['torque']==[0]*6))
            atomic(a.output/'final.json',{'fault':fault,'torque_off_confirmed':off,
                'may_remain_powered':not off,'last_sample':bus.last_observed,
                'motion_or_grasp_success':False})
            save_json(a.output/'write_packets.json',bus.wire.writes);bus.close()
        if pair is not None:pair.close()
    return 2 if fault else 0


if __name__=='__main__':raise SystemExit(main())
