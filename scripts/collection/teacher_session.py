"""Device-owning, single-thread GUI session. No Tk imports and no student control."""
import hashlib
import importlib.util
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

spec = importlib.util.spec_from_file_location('gui_teacher_backend', Path(__file__).with_name('record_teacher.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
ROOT = r.ROOT


class Session:
    def __init__(self):
        self.pair = self.teacher = self.stack = self.writer = None
        self.settings = None
        self.frames = {}
        self.positions = None
        self.health = {}
        self.error = None
        self.index = 0
        self.last = {}
        self.started = None
        self.elapsed = 0.0
        self.history = []
        self.previous_sample = None
        self.sample_hz = 0.0
        self.overruns = 0
        self.device_close_failed = False

    @property
    def recording(self): return self.writer is not None and not self.writer.closed

    @property
    def connected(self): return self.pair is not None and self.teacher is not None

    def connect(self, settings):
        if self.device_close_failed: raise RuntimeError('上次设备关闭未确认，请重启应用后再连接')
        if self.connected: raise RuntimeError('已连接；更换配置前请先断开')
        settings = dict(settings)
        if settings['mode'] not in ('simulate','hardware'): raise ValueError('未知模式')
        config = r.load_cameras(settings['cameras_config']) if settings['mode']=='hardware' else {
            'cameras':[{'name':'workspace','device_index':0},{'name':'wrist','device_index':1}]}
        self.stack = ExitStack()
        try:
            self.pair = r.CameraPair(config, synthetic=settings['mode']=='simulate')
            if settings['mode']=='hardware':
                self.robot = json.loads(Path(settings['config']).read_text())
                self.teacher = r.ReadOnlyTeacher(self.robot, self.stack, 'auto')
            else:
                self.robot = None
                self.teacher = r.SyntheticTeacher()
            self.settings = settings
            self.error = None
            self.previous_sample = None
            self.tick()
        except BaseException:
            self.release_devices()
            raise

    def start(self, task, output, duration, rate, confirmed):
        if not self.connected: raise RuntimeError('请先连接并核对两路画面')
        if self.writer is not None: raise RuntimeError('请先保存或丢弃上一条episode')
        if not confirmed: raise RuntimeError('请先确认已复位、两路取景与教师扭矩关闭')
        if not task.strip(): raise ValueError('任务名称不能为空')
        if not math.isfinite(duration) or not 0<duration<=60: raise ValueError('时长需在(0,60]秒')
        if not math.isfinite(rate) or not 1<=rate<=50: raise ValueError('频率需在1–50Hz')
        # Do not claim student actions; teacher-demo quality remains a separate label.
        meta={'schema_version':2,'record_kind':'teacher_readonly',
              'source':'hardware_teacher_only' if self.settings['mode']=='hardware' else 'synthetic_teacher_only',
              'task':task.strip(),'motion_enabled':False,'diagnostic':False,'teacher_demo_eligible':False,
              'state_role':'teacher','state_unit':'encoder_ticks','joint_order':list(r.follow.IDS),
              'action_semantics':'none_no_student_commands','camera_names':list(r.NAMES),
              'camera':self.pair.info,'requested_rate_hz':rate,'requested_duration_s':duration,
              'max_camera_age_ms':150,'max_camera_skew_ms':100,'interface':'desktop_gui',
              'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__).resolve(),Path(__file__).with_name('teacher_gui.py'),
                           Path(__file__).with_name('record_teacher.py'),Path(__file__).with_name('record_episode.py'))}}
        self.writer = r.core.EpisodeWriter(Path(output),meta)
        try:
            r.core.atomic_json(self.writer.path/'cameras_config.json',self.pair.config)
            r.core.atomic_json(self.writer.path/'motor_snapshot.json',{'teacher':self.teacher.snapshot})
            if self.robot is not None: r.core.atomic_json(self.writer.path/'robot_config.json',self.robot)
            self.duration,self.rate = duration,rate
            self.started = time.monotonic()
            self.elapsed = 0.0
            self.index,self.last,self.overruns = 0,{},0
            self.error = None
        except Exception as exc:
            self.writer.close('fault',str(exc))
            raise

    def tick(self):
        if not self.connected: return
        before = time.monotonic()
        positions,timing,health = self.teacher.sample()
        frames = self.pair.latest()
        row = r.make_row(self.index,positions,timing,health,frames,self.last,150,100)
        self.positions,self.health,self.frames = positions,health,frames
        if self.previous_sample is not None:
            dt = before-self.previous_sample
            if dt>0: self.sample_hz = 1/dt
        self.previous_sample = before
        if self.recording:
            self.writer.check()
            self.writer.submit(row,frames)
            self.index += 1
            work = time.monotonic()-before
            if work>1/self.rate: self.overruns += 1
            if work>=.25: raise RuntimeError('采样工作周期超过250ms')
            if time.monotonic()-self.started>=self.duration: self.stop('duration_reached')

    def stop(self, reason='operator_stop', error=None):
        if self.recording:
            self.elapsed = time.monotonic()-self.started
            self.writer.metadata['actual_duration_s'] = self.elapsed
            self.writer.metadata['observed_sample_hz'] = self.index/self.elapsed if self.elapsed>0 else None
            self.writer.metadata['overrun_cycles']=self.overruns
            self.writer.close(reason,error)
        if error: self.error=error

    def label(self, label):
        if self.writer is None or not self.writer.closed: raise RuntimeError('请先停止采集')
        path = self.writer.finalize(label)
        self.history.append({'path':str(path),'label':label,'frames':self.writer.count})
        self.writer = None
        self.started = None
        return path

    def release_devices(self):
        errors=[]
        if self.pair is not None:
            try: self.pair.close()
            except Exception as exc: errors.append(str(exc))
            self.pair = None
        if self.stack is not None:
            try: self.stack.close()
            except Exception as exc: errors.append(str(exc))
            self.stack = None
        self.teacher = None
        self.frames = {}
        if errors:
            self.device_close_failed=True
            self.error='设备关闭未确认：'+'; '.join(errors)
            return self.error
        return None

    def disconnect(self):
        self.stop('disconnected')
        error=self.release_devices()
        if error and self.writer is not None:
            self.writer.metadata.update(status='aborted',error=error,training_eligible=False)
            r.core.atomic_json(self.writer.path/'metadata.json',self.writer.metadata)

    def fail(self, error):
        self.stop('fault',str(error))
        self.error = str(error)
        self.release_devices()

    def snapshot(self):
        pending = self.writer is not None and self.writer.closed
        status = 'recording' if self.recording else ('review' if pending else ('ready' if self.connected else 'disconnected'))
        return {'status':status,'connected':self.connected,'error':self.error,
                'mode':self.settings['mode'] if self.settings else None,
                'positions':self.positions,'health':self.health,'frames':dict(self.frames),
                'frame_count':self.writer.count if self.writer else 0,'submitted':self.index,
                'elapsed':time.monotonic()-self.started if self.recording else self.elapsed,
                'sample_hz':self.sample_hz,'episode':str(self.writer.path) if self.writer else None,
                'aborted':pending and self.writer.metadata['status']=='aborted',
                'history':list(self.history)}
