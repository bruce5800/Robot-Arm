"""Measured local geometry and bounded joint motion, independent of robot FK."""
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from calibrate_grasp_cameras import save_json
from guarded_position_bus import PositionSession,ensure
from local_visual_geometry import local_tool_measurement,board_pose,cube_measurement
from audit_local_gauge import external_marker_pixels,fixed_reference_check
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'collection'))
from native_camera_pair import NativeCameraPair

AXIS_WEIGHT_M=.08


class VisionUnavailable(ValueError):pass


def erase_empty_probe_cycles(path):
    """Erase completed EMPTY configuration loops without creating new edges."""
    result=[];indices={}
    for goal in path:
        key=tuple(goal)
        if key in indices:
            result=result[:indices[key]+1];indices={tuple(v):i for i,v in enumerate(result)}
        else:indices[key]=len(result);result.append(list(goal))
    return result


class Runtime:
    def __init__(self,gauge,output,*,observation_max_position95_m=.002):
        self.gauge=gauge;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.pair=None;self.bus=None;self.path=[];self.records=[];self.counter=0
        self.reference_pixels=None;self.torque_off_confirmed=False
        self.observation_max_position95_m=observation_max_position95_m
        try:
            self.pair=NativeCameraPair(gauge['cameras_config'],duration=180)
            frames=self.frames();self.reference_pixels=external_marker_pixels(self.decode(frames['workspace']))
            ensure(len(self.reference_pixels)>=4,'起点手外参考不足')
            self.bus=PositionSession(gauge['robot_config'],envelope_reference=gauge['contact_raw'])
        except BaseException:
            self.close();raise

    def frames(self):
        frames=self.pair.latest();now=time.monotonic_ns()
        ensure(all(0<=now-f['arrival_ns']<150_000_000 for f in frames.values()),'相机帧过期')
        ensure(abs(frames['workspace']['arrival_ns']-frames['wrist']['arrival_ns'])<100_000_000,'双路帧时间差超限')
        return frames

    @staticmethod
    def decode(frame):return cv2.imdecode(np.frombuffer(frame['bytes'],np.uint8),cv2.IMREAD_COLOR)

    def arm(self):
        self.bus.arm_at_supported_pose(supported_confirmed=True,acknowledge_auto_enable_preload=True)
        self.path=[list(self.bus.goals)]

    def tick(self,goal=None,*,label='',observe=False):
        start=time.monotonic();s=self.bus.sample()
        if goal is None:ensure(max(abs(q-g) for q,g in zip(s['positions'],self.bus.goals))<=22,'实际跟随误差超过22刻度')
        if goal is not None:
            self.bus.command(list(map(int,goal)));self.path.append(list(self.bus.goals))
        record={'index':self.counter,'label':label,'sample':s,'goals':list(self.bus.goals)};self.counter+=1
        frames=self.frames()
        if observe:
            ensure(all(abs(s['read_end_ns']-f['arrival_ns'])<=100_000_000 for f in frames.values()),'图像关节时间配对超限')
            im=self.decode(frames['wrist'])
            try:point,axis,quality=local_tool_measurement(im,self.gauge['intrinsics']['wrist'],self.gauge,max_position95_m=self.observation_max_position95_m)
            except ValueError as exc:raise VisionUnavailable(str(exc)) from exc
            record.update(point_board_m=point.tolist(),axis_board=axis.tolist(),quality=quality)
        if observe or self.counter%5==0:
            folder=self.output/f'frame_{self.counter:05d}';folder.mkdir()
            for n,f in frames.items():(folder/f'{n}.jpg').write_bytes(f['bytes'])
            record['frame_folder']=str(folder)
            record['frame_times']={n:f['arrival_ns'] for n,f in frames.items()}
        self.records.append(record)
        save_json(self.output/'live_status.json',record)
        time.sleep(max(0,.05-(time.monotonic()-start)))
        return record

    def ramp(self,target,*,label):
        target=np.asarray(target,dtype=int)
        for _ in range(600):
            current=np.array(self.bus.goals)
            if np.array_equal(current,target):return
            step=np.clip(target-current,-2,2);self.tick(current+step,label=label);time.sleep(.05)
        raise ValueError('关节路径超出600步预算')

    def measure(self,label,*,count=7):
        values=[];errors=[];deadline=time.monotonic()+3.
        while time.monotonic()<deadline:
            try:
                record=self.tick(label=label,observe=True)
                if not values or record['frame_times']['wrist']!=values[-1]['frame_times']['wrist']:values.append(record)
                if len(values)>=count:
                    window=values[-count:];q=np.array([v['sample']['positions'] for v in window])
                    if np.max(np.ptp(q,axis=0))<=3:
                        values=window;break
            except VisionUnavailable as exc:
                errors.append(str(exc))
                # Camera failure never authorizes new targets. Continue health
                # reads while waiting briefly for a measurable fresh frame.
                self.bus.sample();time.sleep(.04)
        ensure(len(values)>=count,'视觉测量未恢复：'+';'.join(errors[-2:]))
        values=values[-count:]
        q=np.array([v['sample']['positions'] for v in values]);ensure(np.max(np.ptp(q,axis=0))<=3,'视觉采样时关节未稳定')
        xyz=np.median([v['point_board_m'] for v in values],axis=0)
        axis=np.median([v['axis_board'] for v in values],axis=0);axis/=np.linalg.norm(axis)
        return {'feature':np.r_[xyz,AXIS_WEIGHT_M*axis[:2]],'q':np.median(q,axis=0),'point':xyz,'axis':axis}

    def return_home(self):
        # Exactly retrace the bounded command path for EMPTY calibration probes.
        path=erase_empty_probe_cycles(self.path)
        for goal in reversed(path[:-1]):self.tick(goal,label='retrace_to_support');time.sleep(.05)
        ensure(self.bus.goals==self.bus.home,'回位命令未完成')
        frames=self.frames();check=fixed_reference_check(self.decode(frames['workspace']),{},None,self.reference_pixels)
        save_json(self.output/'scene_return_check.json',check)
        self.bus.release_at_returned_supported_home(scene_unchanged=check['passed']);self.torque_off_confirmed=True

    def close(self):
        if self.bus is not None:
            if self.bus.owned:
                try:self.bus.release_supported();self.torque_off_confirmed=True
                except Exception as exc:
                    save_json(self.output/'power_attention.json',{'torque_off_confirmed':False,
                        'error':str(exc),'action':'仍可能通电，需要现场支撑或切断电源'})
            save_json(self.output/'records.json',self.records)
            save_json(self.output/'write_packets.json',self.bus.wire.writes)
            self.bus.close()
        if self.pair is not None:self.pair.close()
