#!/usr/bin/env python3
"""V1 episode recorder. Default synthetic/offline; real devices require explicit flags."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import queue
import select
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('collection_follow', ROOT/'scripts/teleop/six_axis_follow.py')
follow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(follow)


class EpisodeStop(Exception):
    pass


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


class SyntheticCamera:
    """PPM images, stdlib only. Deliberately never eligible for real-world training."""
    info = {'backend':'synthetic','width':32,'height':24,'format':'ppm'}
    def __init__(self): self.seq = 0
    def latest(self):
        self.seq += 1
        now = time.monotonic_ns()
        pixels = bytes((self.seq%255, 100, 160)) * (32*24)
        return {'sequence':self.seq,'read_start_ns':now,'arrival_ns':now,
                'encoded_ns':now,'extension':'ppm','bytes':b'P6\n32 24\n255\n'+pixels}
    def close(self): pass


class OpenCVCamera:
    def __init__(self, index, width=640, height=480, fps=30, rotation=0):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError('真实相机需安装 requirements-collection.txt；默认模拟模式不需要OpenCV') from exc
        follow.ensure(rotation in (0,90,180,270), "相机旋转只能为0/90/180/270")
        self.rotation = rotation
        self.cv2 = cv2
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.error = None
        self.ready = threading.Event()
        self.info = {'backend':'opencv_avfoundation' if sys.platform=='darwin' else 'opencv',
                     'device_index':index,'requested_width':width,'requested_height':height,
                     'requested_fps':fps,'format':'jpg','rotation_clockwise_deg':rotation,
                     'opencv_version':cv2.__version__,'timestamp_semantics':'host_frame_arrival_not_exposure'}
        self.worker = threading.Thread(target=self._run, args=(index,width,height,fps),daemon=True)
        self.worker.start()
        try:
            follow.ensure(self.ready.wait(8), '相机8秒内无首帧，未允许动作')
            self.latest()
        except BaseException:
            self.close()
            raise

    def _run(self,index,width,height,fps):
        cap = None
        try:
            cv2 = self.cv2
            backend = cv2.CAP_AVFOUNDATION if sys.platform=='darwin' else cv2.CAP_ANY
            cap = cv2.VideoCapture(index,backend)
            follow.ensure(cap.isOpened(),'相机打开失败')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
            cap.set(cv2.CAP_PROP_FPS,fps)
            self.info.update(actual_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                             actual_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            seq = 0
            black_since = None
            while not self.stop.is_set():
                start = time.monotonic_ns()
                ok,img = cap.read()
                arrival = time.monotonic_ns()
                follow.ensure(ok and img is not None,'相机读取失败')
                # Ignore transient startup black frames; reject persistent near-black input.
                if float(img.mean())<1 and float(img.std())<1:
                    if black_since is None: black_since=time.monotonic()
                    follow.ensure(time.monotonic()-black_since<2,'相机持续黑帧，请检查遮挡/设备身份')
                    continue
                black_since=None
                if self.rotation:
                    rotation_code = {90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}
                    img = cv2.rotate(img, rotation_code[self.rotation])
                ok,encoded = cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])
                follow.ensure(ok,'图像编码失败')
                seq += 1
                frame = {'sequence':seq,'read_start_ns':start,'arrival_ns':arrival,
                         'encoded_ns':time.monotonic_ns(),'extension':'jpg','bytes':encoded.tobytes()}
                with self.lock: self.frame = frame
                self.ready.set()
        except Exception as exc:
            self.error = str(exc)
            self.ready.set()
        finally:
            if cap is not None: cap.release()

    def latest(self):
        follow.ensure(self.error is None, f'相机异常：{self.error}')
        with self.lock: frame = self.frame
        follow.ensure(frame is not None,'没有相机帧')
        return frame

    def close(self):
        self.stop.set()
        self.worker.join(timeout=2)
        if self.worker.is_alive():
            raise RuntimeError('相机线程尚未退出；请结束进程，勿继续下一episode')


class EpisodeWriter:
    def __init__(self, output, metadata, capacity=64):
        output.mkdir(parents=True,exist_ok=True)
        self.path = output / (time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:10]+'.partial')
        self.path.mkdir()
        (self.path/'images/workspace').mkdir(parents=True)
        self.metadata = dict(metadata, schema_version=metadata.get('schema_version',1), status='recording',
                             created_unix_ns=time.time_ns(), frame_count=0, training_eligible=False)
        atomic_json(self.path/'metadata.json',self.metadata)
        self.queue = queue.Queue(maxsize=capacity)
        self.error = None
        self.count = 0
        self.closed = False
        self.worker = threading.Thread(target=self._run,daemon=True)
        self.worker.start()

    def check(self):
        follow.ensure(self.error is None, f'磁盘写入失败：{self.error}')
        follow.ensure(not self.closed,'episode写入器已关闭')

    def submit(self,row,frame):
        self.check()
        try: self.queue.put_nowait((row,frame))
        except queue.Full as exc: raise RuntimeError('写入队列已满，停止而非丢弃训练帧') from exc

    def _run(self):
        try:
            with (self.path/'frames.jsonl').open('x') as out:
                while True:
                    item = self.queue.get()
                    if item is None: break
                    row,frame = item
                    frames = {'workspace':frame} if 'bytes' in frame else frame
                    for name, camera_frame in frames.items():
                        image = self.path/row['observation']['images'][name]['path']
                        follow.ensure(image.resolve().is_relative_to(self.path.resolve()),'图像路径逃逸')
                        image.parent.mkdir(parents=True,exist_ok=True)
                        if not image.exists(): image.write_bytes(camera_frame['bytes'])
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
                    out.flush()
                    self.count += 1
        except Exception as exc: self.error = str(exc)

    def close(self, reason, error=None):
        if self.closed: return
        # Bounded drain; never block hardware cleanup on disk IO.
        deadline = time.monotonic()+5
        while self.worker.is_alive() and self.error is None:
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                if time.monotonic()>deadline:
                    self.error='writer drain timeout'
                    break
        self.worker.join(timeout=5)
        if self.worker.is_alive(): self.error='writer thread did not stop'
        self.closed = True
        self.metadata.update(status='pending_review' if not (error or self.error) else 'aborted',
                             frame_count=self.count,termination_reason=reason,
                             error=error or self.error)
        atomic_json(self.path/'metadata.json',self.metadata)

    def finalize(self, label):
        follow.ensure(self.closed,'先结束episode再标记')
        follow.ensure(label in ('success','failure','discard'),'非法标签')
        follow.ensure(not self.worker.is_alive(),'写入线程未结束，禁止完成episode')
        follow.ensure(label=='discard' or self.count>0,'空episode不可保存为完整演示')
        aborted = self.metadata['status']=='aborted'
        follow.ensure(not aborted or label=='discard','异常episode只可丢弃/保留partial，不可标记成功')
        self.metadata.update(status='discarded' if label=='discard' else 'complete',label=label,
                             success=label=='success',
                             training_eligible=(label=='success' and self.count>0 and
                               self.metadata.get('source')=='hardware' and
                               self.metadata.get('motion_enabled') is True and not aborted))
        if self.metadata.get('record_kind')=='teacher_readonly':
            self.metadata['teacher_demo_eligible'] = bool(label=='success' and self.count>0 and
                self.metadata.get('source')=='hardware_teacher_only' and not aborted and
                not self.metadata.get('diagnostic'))
        atomic_json(self.path/'metadata.json',self.metadata)
        suffix = '.discarded' if label=='discard' else '.episode'
        new = self.path.with_suffix(suffix)
        self.path.rename(new)
        self.path = new
        return new


class Recorder:
    def __init__(self,writer,camera,max_age_ms=150,interactive=True):
        self.writer,self.camera = writer,camera
        self.max_age_ns = int(max_age_ms*1e6)
        self.interactive = interactive
        self.index = 0
        self.pending = None
        self.last_camera_sequence = None

    def start(self,config,teacher,student):
        # Read-only hardware snapshot before enabling torque. No P changes.
        motors = {}
        for role,bus in (('teacher',teacher),('student',student)):
            motors[role] = [{'id':i,'P':bus.byte(i,21),'D':bus.byte(i,22),'I':bus.byte(i,23),
                             'mode':bus.byte(i,33),'torque':bus.byte(i,40)} for i in follow.IDS]
        atomic_json(self.writer.path/'robot_config.json',config)
        atomic_json(self.writer.path/'motor_snapshot.json',motors)
        self.writer.metadata['read_modes'] = {'teacher':teacher.read_mode,'student':student.read_mode}
        atomic_json(self.writer.path/'metadata.json',self.writer.metadata)

    def before_enable(self):
        # Operator may have spent minutes at the confirmation prompt.
        self.writer.check()
        frame = self.camera.latest()
        age = time.monotonic_ns()-frame['arrival_ns']
        follow.ensure(0<=age<=self.max_age_ns,'使能前相机帧过期，拒绝开启扭矩')

    def prepare(self,t,s,goals,timing):
        self.writer.check()
        if self.interactive and select.select([sys.stdin],[],[],0)[0]:
            if sys.stdin.readline() == '': raise EpisodeStop('stdin_closed')
            raise EpisodeStop('operator_stop')
        frame = self.camera.latest()
        now = time.monotonic_ns()
        age = now-frame['arrival_ns']
        follow.ensure(0<=age<=self.max_age_ns,'相机帧过期，禁止继续发送动作')
        image_path = f"images/workspace/{frame['sequence']:09d}.{frame['extension']}"
        self.pending = ({'sequence':self.index,'observation':{'state':list(s),
                            'images':{'workspace':{'path':image_path,
                            'camera_sequence':frame['sequence'],
                            'arrival_ns':frame['arrival_ns'],'read_start_ns':frame['read_start_ns'],
                            'encoded_ns':frame['encoded_ns'],'age_at_prepare_ns':age,
                            'reused':frame['sequence']==self.last_camera_sequence}}},
                         'teacher_position_raw':list(t),'mapped_goal':list(goals),
                         'timing':dict(timing,prepared_ns=now)},frame)
        self.last_camera_sequence = frame['sequence']

    def commit(self,action,start,end):
        follow.ensure(self.pending is not None,'缺少待提交观测')
        row,frame = self.pending
        row.update(action=list(action) if action is not None else None,
                   action_sent=action is not None,
                   action_delivery=('synthetic_no_hardware' if self.writer.metadata.get('source')=='synthetic'
                                    else 'sdk_tx_success_not_servo_ack') if action is not None else 'not_sent')
        row['timing'].update(action_send_start_ns=start,action_send_end_ns=end)
        self.writer.submit(row,frame)
        self.pending = None
        self.index += 1


def simulate(recorder,duration,rate):
    for n in range(max(1,int(duration*rate))):
        now = time.monotonic_ns()
        state = [2048+int(10*math.sin(n/10))]*6
        recorder.prepare(state,state,state,{'teacher_read_start_ns':now,'teacher_read_end_ns':now,
                                          'student_read_start_ns':now,'student_read_end_ns':now})
        send_start=time.monotonic_ns()
        recorder.commit(state,send_start,time.monotonic_ns())
        time.sleep(1/rate)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('simulate','hardware'),default='simulate')
    p.add_argument('--enable-motion',action='store_true',help='仅hardware模式可使能六轴；默认只读预览')
    p.add_argument('--config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--output',type=Path,default=ROOT/'data/demonstrations')
    p.add_argument('--task',required=True)
    p.add_argument('--duration',type=float,default=15)
    p.add_argument('--rate',type=float,default=20)
    p.add_argument('--camera-index',type=int,help='hardware必须显式指定；系统设备索引可能变化')
    p.add_argument('--max-camera-age-ms',type=float,default=150)
    p.add_argument('--read-mode',choices=('sync','auto','sequential'),default='auto')
    p.add_argument('--speed',type=int,default=600)
    p.add_argument('--acc',type=int,default=50)
    p.add_argument('--noninteractive',action='store_true',help='仅simulate，自动保存为synthetic，绝非真人示教')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    follow.ensure(math.isfinite(args.duration) and 0<args.duration<=60,'单episode时长需在(0,60]秒')
    follow.ensure(math.isfinite(args.rate) and 1<=args.rate<=50,'采集频率需在1–50Hz；不保证达到请求值')
    follow.ensure(math.isfinite(args.max_camera_age_ms) and 0<args.max_camera_age_ms<=250,'相机新鲜度需在(0,250]ms')
    follow.ensure(1<=args.speed<=32767 and 1<=args.acc<=254,'速度/加速度编码越界')
    follow.ensure(not args.enable_motion or args.mode=='hardware','simulate不能enable-motion')
    follow.ensure(not args.noninteractive or args.mode=='simulate','hardware必须有人交互确认')
    follow.ensure(args.mode!='hardware' or args.camera_index is not None,'hardware必须显式指定camera-index')
    if args.mode=='hardware': follow.ensure(sys.stdin.isatty(),'硬件采集需交互终端')
    while True:
        camera=None
        writer=None
        error=None
        reason='duration_reached'
        try:
            camera = SyntheticCamera() if args.mode=='simulate' else OpenCVCamera(args.camera_index)
            if not args.noninteractive:
                input('每次停止会卸力，请做好支撑。回车准备本episode；运行中回车结束，Ctrl+C异常停止。')
            meta={'source':'synthetic' if args.mode=='simulate' else 'hardware','task':args.task,
                  'python_version':sys.version,'motion_enabled':args.enable_motion,'requested_rate_hz':args.rate,
                  'requested_duration_s':args.duration,'joint_order':list(follow.IDS),
                  'state_unit':'encoder_ticks','action_unit':'absolute_encoder_ticks',
                  'pairing':'student_pre_action_observation_with_subsequent_sent_goal',
                  'camera':dict(camera.info),'max_camera_age_ms':args.max_camera_age_ms,
                  'speed':args.speed,'acc':args.acc,
                  'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (Path(__file__).resolve(), ROOT/'scripts/teleop/six_axis_follow.py')}}
            writer=EpisodeWriter(args.output,meta)
            recorder=Recorder(writer,camera,args.max_camera_age_ms,not args.noninteractive)
            if args.mode=='simulate': simulate(recorder,args.duration,args.rate)
            else:
                control_args=['--config',str(args.config),'--duration',str(args.duration),
                              '--rate',str(args.rate),'--read-mode',args.read_mode,
                              '--speed',str(args.speed),'--acc',str(args.acc)]
                if args.enable_motion: control_args.append('--enable-motion')
                follow.main(control_args,recorder=recorder)
        except EpisodeStop as exc: reason=str(exc)
        except (Exception,KeyboardInterrupt) as exc:
            error=f'{type(exc).__name__}: {exc}'
            reason='interrupted' if isinstance(exc,KeyboardInterrupt) else 'fault'
            print('采集中止：'+error,file=sys.stderr)
        finally:
            if camera is not None:
                try: camera.close()
                except Exception as exc: error=(error or '')+f' camera_close: {exc}'
            if writer is not None: writer.close(reason,error)
        if writer is None: return 1
        print(f'已结束：{writer.path}；落盘{writer.count}帧；状态={writer.metadata["status"]}')
        if writer.metadata['status']=='aborted':
            print('异常数据保留为.partial，不进入训练。检查故障后重新启动。')
            return 1
        if args.noninteractive:
            print(writer.finalize('success'))
            return 0
        choice=input('s=成功保存，f=失败保存，d=丢弃，r=丢弃并重录，q=保留待审核退出：').strip().lower()
        if choice in ('s','f','d','r'):
            print(writer.finalize({'s':'success','f':'failure','d':'discard','r':'discard'}[choice]))
        if choice!='r': return 0


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    raise SystemExit(main())
