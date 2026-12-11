#!/usr/bin/env python3
"""Teacher READ ONLY + workspace/wrist cameras. Never opens a student bus or sends actions."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import select
import signal
import sys
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('teacher_record_core', Path(__file__).with_name('record_episode.py'))
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
follow = core.follow
NAMES = ('workspace','wrist')


def load_cameras(path):
    config = json.loads(Path(path).read_text())
    cameras = config.get('cameras',[])
    follow.ensure(len(cameras)==2 and {c.get('name') for c in cameras}==set(NAMES),
                  '必须分别配置workspace和wrist两台相机')
    indices = []
    for c in cameras:
        index = c.get('device_index')
        follow.ensure(type(index)==int and index>=0,'相机device_index必须为非负整数')
        indices.append(index)
        follow.ensure(c.get('rotation',0) in (0,90,180,270),'rotation必须为0/90/180/270')
        for field,default in (('width',640),('height',480),('fps',30)):
            follow.ensure(type(c.get(field,default))==int and c.get(field,default)>0, f'无效相机参数：{field}')
    follow.ensure(len(set(indices))==2,'两路相机不能使用同一设备索引')
    return config


def resolve_camera_indices(config, inventory=None):
    resolved=json.loads(json.dumps(config))
    devices=resolved['cameras']
    if not any(c.get('device_unique_id') for c in devices):return resolved
    follow.ensure(all(c.get('device_unique_id') for c in devices),'两台相机都需配置唯一ID')
    if inventory is None:
        follow.ensure(sys.platform=='darwin','当前唯一ID解析仅实现macOS AVFoundation')
        cache=Path(tempfile.gettempdir())/'robot_camera_swift_module_cache'
        result=subprocess.run(['swift','-module-cache-path',str(cache),
            str(Path(__file__).with_name('list_cameras.swift'))],capture_output=True,text=True,timeout=30)
        follow.ensure(result.returncode==0,'原生相机枚举失败：'+result.stderr[-1000:])
        inventory=json.loads(result.stdout)
    for camera in devices:
        matches=[item for item in inventory if item['unique_id']==camera['device_unique_id']]
        follow.ensure(len(matches)==1,f"相机唯一ID不存在/不唯一：{camera['name']}；重新枚举确认，不猜设备")
        follow.ensure(matches[0]['name']=='USB摄像头', '配置的设备不是已确认USB相机')
        camera['device_index']=matches[0]['index']
    follow.ensure(len({c['device_index'] for c in devices})==2,'唯一ID指向同一设备')
    return resolved


class CameraPair:
    def __init__(self,config,synthetic=False):
        self.cameras = {}
        self.config = config if synthetic else resolve_camera_indices(config)
        try:
            for c in self.config['cameras']:
                cam = core.SyntheticCamera() if synthetic else core.OpenCVCamera(
                    c['device_index'],c.get('width',640),c.get('height',480),c.get('fps',30),c.get('rotation',0))
                cam.info = dict(cam.info,device_unique_id=c.get('device_unique_id'))
                self.cameras[c['name']] = cam
        except BaseException:
            self.close()
            raise

    @property
    def info(self): return {name:dict(cam.info) for name,cam in self.cameras.items()}

    def latest(self): return {name:cam.latest() for name,cam in self.cameras.items()}

    def close(self):
        errors=[]
        for name,cam in self.cameras.items():
            try: cam.close()
            except Exception as exc: errors.append(f'{name}: {exc}')
        if errors: raise RuntimeError('; '.join(errors))


class ReadOnlyTeacher:
    """Only exposes sampling. All device calls below are inspect/read operations."""
    def __init__(self,config,stack,read_mode):
        port=config['teacher_port']
        follow.ensure(port!=config.get('student_port'),'教师/学生串口配置重复')
        self.bus=follow.Bus(port,1_000_000,stack)  # The sole bus created by this recorder.
        self.bus.inspect()
        self.bus.configure_read(read_mode)
        self.last_health=0
        self.health={}
        self.snapshot={'port':port,'read_mode':self.bus.read_mode,
          'motors':[{'id':i,'P':self.bus.byte(i,21),'D':self.bus.byte(i,22),
                     'I':self.bus.byte(i,23),'mode':self.bus.byte(i,33),
                     'torque':self.bus.byte(i,40)} for i in follow.IDS]}

    def sample(self):
        if time.monotonic()-self.last_health>=.5:
            torque=[self.bus.byte(i,40) for i in follow.IDS]
            follow.ensure(not any(torque),'教师端扭矩已开启，停止只读采集；不会改写扭矩')
            voltage=[self.bus.byte(i,62)/10 for i in follow.IDS]
            follow.ensure(all(6.5<=x<=8 for x in voltage),'教师端电压超出当前软件预检范围')
            self.health={'timestamp_ns':time.monotonic_ns(),'torque':torque,'voltage':voltage}
            self.last_health=time.monotonic()
        start=time.monotonic_ns()
        pos=self.bus.positions()
        end=time.monotonic_ns()
        follow.ensure(len(pos)==6 and all(type(x)==int and 0<=x<=4095 for x in pos),'教师端位置无效')
        return pos,{'teacher_read_start_ns':start,'teacher_read_end_ns':end},dict(self.health)


class SyntheticTeacher:
    snapshot={'backend':'synthetic','no_devices':True}
    def __init__(self): self.n=0
    def sample(self):
        now=time.monotonic_ns();self.n+=1
        return [2048+int(10*math.sin(self.n/10))]*6,{
            'teacher_read_start_ns':now,'teacher_read_end_ns':now},{'synthetic':True}


def make_row(index,positions,timing,health,frames,last_sequences,max_age_ms,max_skew_ms):
    follow.ensure(set(frames)==set(NAMES),'双相机缺失一路')
    now=time.monotonic_ns()
    arrivals=[f['arrival_ns'] for f in frames.values()]
    skew=max(arrivals)-min(arrivals)
    follow.ensure(skew<=max_skew_ms*1e6,'两相机主机到达时间差超限')
    images={}
    for name,frame in frames.items():
        age=now-frame['arrival_ns']
        follow.ensure(0<=age<=max_age_ms*1e6,f'{name}相机帧过期')
        images[name]={'path':f"images/{name}/{frame['sequence']:09d}.{frame['extension']}",
                      'camera_sequence':frame['sequence'],'arrival_ns':frame['arrival_ns'],
                      'read_start_ns':frame['read_start_ns'],'encoded_ns':frame['encoded_ns'],
                      'age_at_prepare_ns':age,'reused':last_sequences.get(name)==frame['sequence']}
    last_sequences.update({name:f['sequence'] for name,f in frames.items()})
    return {'sequence':index,'observation':{'state':list(positions),'state_role':'teacher','images':images},
            'teacher_position_raw':list(positions),'student_state':None,
            'action':None,'action_sent':False,'action_delivery':'not_sent_teacher_readonly',
            'teacher_health':health,'camera_arrival_skew_ns':skew,
            'timing':dict(timing,prepared_ns=now,action_send_start_ns=None,action_send_end_ns=None)}


def record_loop(teacher,pair,writer,duration,rate,max_age_ms,max_skew_ms,interactive):
    start=time.monotonic();next_tick=start;index=0;last={};overruns=0
    while time.monotonic()-start<duration:
        if interactive and select.select([sys.stdin],[],[],0)[0]:
            sys.stdin.readline()
            return 'operator_stop'
        tick=time.monotonic()
        writer.check()
        pos,timing,health=teacher.sample()
        frames=pair.latest()
        row=make_row(index,pos,timing,health,frames,last,max_age_ms,max_skew_ms)
        writer.submit(row,frames)
        index+=1
        follow.ensure(time.monotonic()-tick<.25,'采样工作周期超过250ms，停止并保留partial')
        next_tick+=1/rate
        if time.monotonic()>next_tick:
            overruns+=1;next_tick=time.monotonic()
        time.sleep(max(0,next_tick-time.monotonic()))
    writer.metadata.update(overrun_cycles=overruns)
    return 'duration_reached'


def preview(pair,output,max_age_ms,max_skew_ms):
    # Bounded snapshot only. No bus constructed, no continuous GUI capture left running.
    frames=pair.latest()
    now=time.monotonic_ns()
    make_row(0,[2048]*6,{'teacher_read_start_ns':now,'teacher_read_end_ns':now},{},frames,{},max_age_ms,max_skew_ms)
    output.mkdir(parents=True,exist_ok=True)
    for name,frame in frames.items():
        (output/f'{name}.{frame["extension"]}').write_bytes(frame['bytes'])
    core.atomic_json(output/'camera_info.json',pair.info)
    print(f'双相机预览快照：{output}')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('simulate','hardware'),default='simulate')
    p.add_argument('--task',default='teacher_pick')
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--cameras-config',type=Path,default=ROOT/'configs/cameras.local.json')
    p.add_argument('--output',type=Path,default=ROOT/'data/demonstrations')
    p.add_argument('--duration',type=float,default=15)
    p.add_argument('--rate',type=float,default=20)
    p.add_argument('--max-camera-age-ms',type=float,default=150)
    p.add_argument('--max-camera-skew-ms',type=float,default=100)
    p.add_argument('--read-mode',choices=('auto','sync','sequential'),default='auto')
    p.add_argument('--preview',action='store_true',help='仅双相机快照，不连接任何机械臂')
    p.add_argument('--diagnostic',action='store_true',help='最多10秒，只做连接自测，不标为示教')
    p.add_argument('--noninteractive',action='store_true',help='仅模拟、preview或短时diagnostic允许')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    follow.ensure(math.isfinite(args.duration) and 0<args.duration<=60,'duration需在(0,60]秒')
    follow.ensure(math.isfinite(args.rate) and 1<=args.rate<=50,'rate需在1–50Hz')
    for value in (args.max_camera_age_ms,args.max_camera_skew_ms):
        follow.ensure(math.isfinite(value) and 0<value<=250,'帧龄/两路到达时间差需在(0,250]ms')
    follow.ensure(not args.diagnostic or args.duration<=10,'诊断最多10秒')
    follow.ensure(not args.noninteractive or args.mode=='simulate' or args.preview or args.diagnostic,
                  '真实示教需交互确认，不能无人值守')
    if args.mode=='hardware' and not (args.preview or args.diagnostic):
        follow.ensure(sys.stdin.isatty(),'真实示教需交互终端')
    config=load_cameras(args.cameras_config) if args.mode=='hardware' else {
        'cameras':[{'name':'workspace','device_index':1},{'name':'wrist','device_index':2}]}
    if args.mode=='hardware' and not (args.preview or args.diagnostic):
        follow.ensure(all((c.get('role_verified_by_user') or c.get('role_verified_by_visual_check')) and c.get('framing_verified_by_user')
                          for c in config['cameras']),
                      '请先用--preview检查两路身份/取景，再在相机配置标记验证完成')
    while True:
        pair=None;writer=None;error=None;reason='duration_reached'
        try:
            pair=CameraPair(config,synthetic=args.mode=='simulate')
            if args.preview:
                preview(pair,args.output,args.max_camera_age_ms,args.max_camera_skew_ms)
                return 0
            if not args.noninteractive:
                input('教师只读，不打开学生端，不使能/卸力。回车开始；运行中回车结束，Ctrl+C异常停止。')
            meta={'schema_version':2,'record_kind':'teacher_readonly',
                  'source':'hardware_teacher_only' if args.mode=='hardware' else 'synthetic_teacher_only',
                  'task':args.task,'motion_enabled':False,'diagnostic':args.diagnostic,
                  'teacher_demo_eligible':False,'state_role':'teacher',
                  'state_unit':'encoder_ticks','joint_order':list(follow.IDS),
                  'action_semantics':'none_no_student_commands','camera_names':list(NAMES),
                  'camera':pair.info,'requested_rate_hz':args.rate,'requested_duration_s':args.duration,
                  'max_camera_age_ms':args.max_camera_age_ms,'max_camera_skew_ms':args.max_camera_skew_ms,
                  'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__).resolve(),Path(__file__).with_name('record_episode.py'),
                              ROOT/'scripts/teleop/six_axis_follow.py')}}
            writer=core.EpisodeWriter(args.output,meta)
            core.atomic_json(writer.path/'cameras_config.json',pair.config)
            with ExitStack() as stack:
                if args.mode=='hardware':
                    robot=json.loads(args.config.read_text())
                    teacher=ReadOnlyTeacher(robot,stack,args.read_mode)
                    core.atomic_json(writer.path/'robot_config.json',robot)
                else: teacher=SyntheticTeacher()
                core.atomic_json(writer.path/'motor_snapshot.json',{'teacher':teacher.snapshot})
                reason=record_loop(teacher,pair,writer,args.duration,args.rate,args.max_camera_age_ms,
                                   args.max_camera_skew_ms,not args.noninteractive)
        except (Exception,KeyboardInterrupt) as exc:
            error=f'{type(exc).__name__}: {exc}';reason='fault'
            print(error,file=sys.stderr)
        finally:
            if pair is not None:
                try:pair.close()
                except Exception as exc:error=(error or '')+f' camera_close: {exc}'
            if writer is not None:writer.close(reason,error)
            if args.preview and error:raise RuntimeError(error)
        if writer is None:return 1
        print(f'{writer.path} | frames={writer.count} | {writer.metadata["status"]}')
        if writer.metadata['status']=='aborted':return 1
        if args.noninteractive:
            print(writer.finalize('failure' if args.diagnostic else 'success'))
            return 0
        choice=input('s成功/f失败/d丢弃/r丢弃重录/q保留待审核：').strip().lower()
        if choice in ('s','f','d','r'):
            print(writer.finalize({'s':'success','f':'failure','d':'discard','r':'discard'}[choice]))
        if choice!='r':return 0


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    raise SystemExit(main())
