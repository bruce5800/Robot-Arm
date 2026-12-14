#!/usr/bin/env python3
"""Manual robot/world hand-eye collection. Student READ ONLY; no motor writes."""
import argparse
import base64
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from calibrate_grasp_cameras import ROOT,save_json,table_pose,detect
from robot_eye_geometry import urdf_chain,fit_robot_eye,rotation_log
sys.path.insert(0,str(ROOT/'scripts/collection'))
from native_camera_pair import NativeCameraPair
spec=importlib.util.spec_from_file_location('readonly_handeye_student',Path(__file__).with_name('calibrate_student_range.py'))
student=importlib.util.module_from_spec(spec);spec.loader.exec_module(student)


def stable_sample(history,now_ns):
    recent=[s for s in history if now_ns-s['read_end_ns']<500_000_000]
    if len(recent)<7:raise ValueError('请支撑臂身并停稳约半秒')
    if now_ns-recent[-1]['read_end_ns']>100_000_000:raise ValueError('学生位置数据过期')
    q=np.asarray([s['positions'] for s in recent])
    if q.shape!=(len(recent),6) or not np.isfinite(q).all() or np.any(q<0) or np.any(q>4095):raise ValueError('六轴读数无效')
    if np.any(np.ptp(q,axis=0)>3):raise ValueError('姿态仍在变化，请停稳再保存')
    if any(s['torque']!=[0]*6 for s in recent):raise ValueError('不是六轴扭矩全关，停止采集')
    return recent[-1]


def board_pixels(found):
    if found is None:raise ValueError('手外标定板角点不足')
    obj,uv=found
    return {tuple(np.round(point,6)):pixel for point,pixel in zip(obj,uv)}


def check_fixed_board(reference,current):
    common=set(reference)&set(current)
    if len(common)<8:raise ValueError('手外可比较角点不足8个')
    errors=np.array([np.linalg.norm(reference[k]-current[k]) for k in common])
    if np.median(errors)>1.5 or np.percentile(errors,95)>3.:
        raise ValueError('固定板或手外相机的角点发生位移，停止本轮拼接')
    return {'common_corners':len(common),'median_displacement_px':float(np.median(errors)),
            'p95_displacement_px':float(np.percentile(errors,95))}


class App:
    def __init__(self,root,args):
        self.root,self.args=root,args
        self.stop=threading.Event();self.lock=threading.Lock();self.history=deque(maxlen=30)
        self.pair=None;self.error=None;self.reference_external=None;self.reference_pixels=None;self.records=[];self.photo=None;self.attempts=[]
        self.last_status=0.;self.last_auto=0.;self.last_attempt_q=None
        self.robot=json.loads(args.robot_config.read_text());self.camera_config=json.loads(args.cameras_config.read_text())
        self.intrinsics={n:json.loads(getattr(args,n+'_intrinsics').read_text()) for n in ('workspace','wrist')}
        for name,value in self.intrinsics.items():
            if not value['quality_gate_passed']:raise ValueError(name+'内参质量尚未通过')
            expected=next(c for c in self.camera_config['cameras'] if c['name']==name)
            if any(expected[k]!=value['camera'][k] for k in ('device_unique_id','width','height','rotation')):raise ValueError(name+'内参与当前相机不匹配')
        if args.resume:
            if json.loads((args.output/'robot_config.json').read_text())!=self.robot:raise ValueError('学生配置变更，拒绝恢复')
            if json.loads((args.output/'cameras_config.json').read_text())!=self.camera_config:raise ValueError('相机配置变更，拒绝恢复')
            self.records=[json.loads(p.read_text()) for p in sorted(args.output.glob('pose_*/pose.json'))]
            self.attempts=sorted(args.output.glob('attempt_*'))
            if self.records:
                self.reference_external=np.asarray(self.records[0]['poses']['workspace']['camera_from_table'])
                self.reference_pixels=board_pixels(detect(cv2.imread(str(args.output/'pose_000/workspace.jpg')),20.))
        save_json(args.output/'robot_config.json',self.robot)
        save_json(args.output/'cameras_config.json',self.camera_config)
        save_json(args.output/'intrinsics.json',self.intrinsics)
        root.title('手眼与关节姿态核验 · 学生端只读')
        root.geometry('1020x740');root.minsize(800,600)
        root.columnconfigure(0,weight=1);root.rowconfigure(2,weight=1)
        ttk.Label(root,text='手动姿态采集 · 程序不驱动或卸力',font=('',20)).grid(row=0,column=0,sticky='w',padx=16,pady=12)
        self.message=tk.StringVar(value='正在连接只读学生端与双相机……')
        ttk.Label(root,textvariable=self.message,wraplength=970).grid(row=1,column=0,sticky='w',padx=16)
        self.view=ttk.Label(root,anchor='center');self.view.grid(row=2,column=0,sticky='nsew',padx=12,pady=8)
        self.joints=tk.StringVar(value='等待学生位置')
        ttk.Label(root,textvariable=self.joints).grid(row=3,column=0,sticky='w',padx=16,pady=5)
        self.confirm=tk.BooleanVar(value=args.operator_conditions_confirmed)
        ttk.Checkbutton(root,text='相机刚性固定在腕部固定架；标定板固定在桌面；手动支撑臂身，空夹爪，不顶止挡',variable=self.confirm).grid(row=4,column=0,sticky='w',padx=16)
        controls=ttk.Frame(root);controls.grid(row=5,column=0,sticky='w',padx=16,pady=12)
        for text,fn in [('保存当前稳定姿态',self.capture),('计算手眼标定候选',self.fit),('结束只读连接',self.close)]:
            ttk.Button(controls,text=text,command=fn).pack(side='left',padx=6)
        self.stats=tk.StringVar(value='至少20个不同姿态；ID1–5各需覆盖至少15度；全程不转整圈、不移动标定板。')
        ttk.Label(root,textvariable=self.stats,wraplength=970).grid(row=6,column=0,sticky='w',padx=16,pady=8)
        self.reader=threading.Thread(target=self.read_student,daemon=True);self.reader.start()
        self.auto=tk.BooleanVar(value=args.auto_collect)
        ttk.Checkbutton(controls,text='自动保存有差异的稳定姿态（只读）',variable=self.auto).pack(side='left',padx=6)
        threading.Thread(target=self.connect_camera,daemon=True).start()
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.tick)

    def read_student(self):
        bus=None
        try:
            bus=student.ReadOnlyStudent(self.robot)
            save_json(self.args.output/'student_snapshot.json',bus.snapshot)
            tracker=student.rotation.RotationTracker()
            while not self.stop.is_set():
                begun=time.monotonic();sample=bus.sample()
                for joint,q in zip(self.robot['joints'],sample['positions']):
                    lo,hi=joint['student_range']
                    if not lo<=q<=hi:raise ValueError(f'ID{joint["id"]}超出本机已标定范围，停止采集')
                tracker.add(sample['positions'][4],sample['read_end_ns'])
                sample['id5_rotation']=tracker.summary()
                with self.lock:self.history.append(sample)
                self.stop.wait(max(0,.05-(time.monotonic()-begun)))
        except Exception as exc:self.error='学生只读采集停止：'+str(exc)
        finally:
            if bus is not None:bus.close()

    def connect_camera(self):
        try:
            pair=NativeCameraPair(self.camera_config,duration=600)
            if self.stop.is_set():pair.close();return
            self.pair=pair
        except Exception as exc:self.error='相机连接失败：'+str(exc)

    def tick(self):
        if self.stop.is_set():return
        try:
            if self.error:raise ValueError(self.error)
            with self.lock:sample=self.history[-1] if self.history else None
            if sample:self.joints.set('学生只读刻度：'+'  '.join(f'ID{i+1} {q}' for i,q in enumerate(sample['positions'])))
            if self.pair is not None:
                frames=self.pair.latest();f=frames['wrist']
                if not 0<=time.monotonic_ns()-f['arrival_ns']<150_000_000:raise ValueError('相机画面过期')
                image=cv2.imdecode(np.frombuffer(f['bytes'],np.uint8),cv2.IMREAD_COLOR)
                cv2.putText(image,f'POSES {len(self.records)}  STUDENT READ ONLY',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,0),2)
                ok,png=cv2.imencode('.png',image)
                if ok:self.photo=tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode());self.view.configure(image=self.photo)
                if self.auto.get() and self.confirm.get() and self.error is None and time.monotonic()-self.last_auto>1.:
                    with self.lock:history=list(self.history)
                    try:
                        stable=stable_sample(history,time.monotonic_ns());q=np.asarray(stable['positions'])
                        fresh_pose=self.last_attempt_q is None or np.max(np.abs(q[:5]-self.last_attempt_q[:5]))>=35
                        unique=not self.records or min(np.max(np.abs(q[:5]-np.asarray(r['student']['positions'])[:5])) for r in self.records)>=35
                        if fresh_pose and unique:
                            self.last_attempt_q=q;self.last_auto=time.monotonic();self.capture()
                    except ValueError:pass
                if time.monotonic()-self.last_status>1.:
                    self.last_status=time.monotonic()
                    for n,value in frames.items():(self.args.output/f'live_{n}.jpg').write_bytes(value['bytes'])
                    save_json(self.args.output/'gui_status.json',{'poses':len(self.records),'attempts':len(self.attempts),
                        'message':self.message.get(),'reader_error':self.error,'auto_collect':self.auto.get(),
                        'timestamp_ns':time.monotonic_ns(),'frame_arrival_ns':{n:f['arrival_ns'] for n,f in frames.items()},
                        'latest_student':sample})
        except Exception as exc:self.message.set(str(exc))
        self.root.after(100,self.tick)

    def capture(self):
        attempt=None
        try:
            if self.error:raise ValueError(self.error)
            if not self.confirm.get():raise ValueError('需先核实并勾选现场条件；程序不会替你固定或支撑机械臂')
            with self.lock:sample=stable_sample(list(self.history),time.monotonic_ns())
            if self.pair is None:raise ValueError('相机未就绪')
            frames=self.pair.latest();now=time.monotonic_ns()
            if any(not 0<=now-f['arrival_ns']<150_000_000 for f in frames.values()):raise ValueError('相机帧过期')
            if abs(frames['wrist']['arrival_ns']-sample['read_end_ns'])>100_000_000:raise ValueError('关节与相机时间差超过100ms')
            attempt=self.args.output/f'attempt_{len(self.attempts):03d}';attempt.mkdir()
            for name,f in frames.items():(attempt/f'{name}.jpg').write_bytes(f['bytes'])
            self.attempts.append(attempt)
            save_json(attempt/'attempt.json',{'student':sample,
                'frames':{n:{k:v for k,v in f.items() if k!='bytes'} for n,f in frames.items()},
                'accepted':False,'motion_commands_sent':False,'reserved_for_fresh_intrinsics_validation':len(self.attempts)<=5})
            poses={}
            for name,f in frames.items():
                image=cv2.imdecode(np.frombuffer(f['bytes'],np.uint8),cv2.IMREAD_COLOR)
                poses[name]=table_pose(image,self.intrinsics[name],20.)
            external=np.asarray(poses['workspace']['camera_from_table'])
            current_pixels=board_pixels(detect(cv2.imdecode(np.frombuffer(frames['workspace']['bytes'],np.uint8),cv2.IMREAD_COLOR),20.))
            if self.reference_pixels is not None:poses['workspace']['fixed_board_check']=check_fixed_board(self.reference_pixels,current_pixels)
            q=np.asarray(sample['positions'])
            if self.records and min(np.max(np.abs(q[:5]-np.asarray(r['student']['positions'])[:5])) for r in self.records)<35:
                raise ValueError('与已有姿态太近；请改变某个姿态轴约3度以上')
            if not 256<q[4]<3840:raise ValueError('本轮避免ID5跨零；请在不绕线的中间区域采样')
            folder=self.args.output/f'pose_{len(self.records):03d}';folder.mkdir()
            for name,f in frames.items():(folder/f'{name}.jpg').write_bytes(f['bytes'])
            record={'kind':'manual_readonly_robot_eye_pose','student':sample,'poses':poses,
                'frames':{n:{k:v for k,v in f.items() if k!='bytes'} for n,f in frames.items()},
                'motion_commands_sent':False,'manual_fixed_board_confirmed':True}
            save_json(folder/'pose.json',record);self.records.append(record)
            saved=json.loads((attempt/'attempt.json').read_text());saved.update(accepted=True,pose_folder=str(folder));save_json(attempt/'attempt.json',saved)
            if self.reference_external is None:self.reference_external=external
            if self.reference_pixels is None:self.reference_pixels=current_pixels
            span=np.ptp([r['student']['positions'][:5] for r in self.records],axis=0)*360/4096
            self.stats.set(f'已保存 {len(self.records)} 姿态 · 五轴跨度° '+', '.join(f'{v:.1f}' for v in span))
            if len(self.records)>=25 and np.all(span>=15):self.auto.set(False)
            self.message.set('已保存。支撑臂身，小幅改变姿态，让手上相机仍能看到固定桌面标定板，再停稳保存。')
        except Exception as exc:
            self.message.set('未保存有效姿态：'+str(exc))
            if attempt is not None:
                saved=json.loads((attempt/'attempt.json').read_text());saved['rejection_reason']=str(exc);save_json(attempt/'attempt.json',saved)

    def fit(self):
        try:
            chain=urdf_chain(ROOT/'apps/student_playground/public/URDF/genkiarm.urdf')
            q=[r['student']['positions'] for r in self.records]
            observed=[r['poses']['wrist']['camera_from_table'] for r in self.records]
            self.message.set('正在计算只读标定候选……');self.root.update_idletasks()
            result=fit_robot_eye(chain,q,observed)
            save_json(self.args.output/f'robot_eye_candidate_{time.time_ns()}.json',result)
            self.message.set('候选质量通过，仍需TCP/夹爪/执行层实物验证' if result['quality_gate_passed'] else '尚未通过：'+','.join(result['quality_gate_issues']))
        except Exception as exc:self.message.set('未生成有效候选：'+str(exc))

    def close(self):
        self.stop.set();self.reader.join(timeout=2)
        if self.pair is not None:self.pair.close()
        self.root.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',action='store_true')
    p.add_argument('--robot-config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--cameras-config',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json')
    p.add_argument('--workspace-intrinsics',type=Path,required=True)
    p.add_argument('--wrist-intrinsics',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--operator-conditions-confirmed',action='store_true')
    p.add_argument('--auto-collect',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not a.hardware:raise ValueError('默认不连接硬件；只读实机需 --hardware')
    if a.output.exists() and not a.resume:raise ValueError('输出已存在，拒绝覆盖原始记录')
    if not a.output.exists():a.output.mkdir(parents=True)
    root=tk.Tk();App(root,a);root.mainloop()


if __name__=='__main__':main()
