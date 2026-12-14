#!/usr/bin/env python3
"""Manual 20mm grasp-centre gauge, camera + student READ ONLY, never motion."""
import argparse
import base64
from collections import deque
import hashlib
import json
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk,messagebox
import sys

import cv2
import numpy as np
from calibrate_grasp_cameras import ROOT,save_json,distortion_quality
from local_visual_geometry import board_pose,cube_measurement,measured_tool,marker_poses,local_tool_measurement,require_consistent_gauge,charuco_pose_groups
from audit_local_gauge import fixed_reference_check,external_marker_pixels
from manual_robot_eye_gui import student,stable_sample
sys.path.insert(0,str(ROOT/'scripts/collection'))
from native_camera_pair import NativeCameraPair


class App:
    def __init__(self,root,args):
        self.root,self.args=root,args
        self.stop=threading.Event();self.lock=threading.Lock();self.history=deque(maxlen=30)
        self.pair=None;self.error=None;self.frames={};self.poses={};self.images={};self.photos={}
        self.reference=None;self.gauge=None;self.last_status=0.
        self.tags={};self.frozen_external=None;self.frozen_pixels=None
        self.robot=json.loads(args.robot_config.read_text());self.config=json.loads(args.cameras_config.read_text())
        self.intrinsics={n:json.loads(getattr(args,n+'_intrinsics').read_text()) for n in ('workspace','wrist')}
        if args.contact_gauge:
            self.gauge=json.loads(args.contact_gauge.read_text());require_consistent_gauge(self.gauge)
            if self.gauge.get('intrinsics')!=self.intrinsics:raise ValueError('恢复基准的内参不符')
            self.reference=np.asarray(self.gauge['cube_reference_board_m'])
            self.frozen_external={'camera_from_board':np.asarray(self.gauge['frozen_external_camera_from_board'])}
            self.frozen_pixels=self.gauge['frozen_external_marker_pixels']
            save_json(args.output/'contact_gauge.json',self.gauge)
        if args.cube_reference:
            self.reference=np.asarray(json.loads((args.cube_reference/'cube_reference.json').read_text())['center_board_m'])
            self.frozen_external=board_pose(cv2.imread(str(args.cube_reference/'cube_reference_images/workspace.jpg')),self.intrinsics['workspace'])
            self.frozen_pixels=external_marker_pixels(cv2.imread(str(args.cube_reference/'cube_reference_images/workspace.jpg')))
            save_json(args.output/'cube_reference.json',dict(center_board_m=self.reference.tolist(),provenance=str(args.cube_reference)))
        for n,k in self.intrinsics.items():
            if not k['quality_gate_passed']:raise ValueError(n+'内参候选未通过检查')
            if not distortion_quality(k['camera_matrix'],k['distortion'],k['image_size_wh'])['passed']:
                raise ValueError(n+'内参反畸变在画面范围内失效，不能用于夹持基准')
        root.title('局部夹持中心标定 · 学生端只读');root.geometry('1120x740');root.minsize(900,620)
        root.columnconfigure(0,weight=1);root.rowconfigure(2,weight=1)
        ttk.Label(root,text='20mm方块夹持基准 · 程序不驱动机械臂',font=('',19)).grid(row=0,column=0,sticky='w',padx=14,pady=12)
        self.message=tk.StringVar(value='1：方块放在板上，距底座16–18cm，暂让夹爪避开方块，再点“记录方块位置”。')
        ttk.Label(root,textvariable=self.message,wraplength=1080).grid(row=1,column=0,sticky='w',padx=14)
        views=ttk.Frame(root);views.grid(row=2,column=0,sticky='nsew',padx=10,pady=8);views.rowconfigure(0,weight=1)
        self.labels={}
        for i,n in enumerate(('workspace','wrist')):
            views.columnconfigure(i,weight=1)
            self.labels[n]=ttk.Label(views,anchor='center');self.labels[n].grid(row=0,column=i,sticky='nsew',padx=5)
        self.q=tk.StringVar(value='连接只读学生端……');ttk.Label(root,textvariable=self.q).grid(row=3,column=0,sticky='w',padx=14)
        controls=ttk.Frame(root);controls.grid(row=4,column=0,sticky='w',padx=14,pady=12)
        self.buttons=[]
        for text,fn in [('1 记录方块位置',self.capture_cube),('2 记录手动轻夹基准',self.capture_contact),('3 记录手动张开位置',self.capture_open),('关闭只读连接',self.close)]:
            button=ttk.Button(controls,text=text,command=fn);button.pack(side='left',padx=5);self.buttons.append(button)
        self.buttons[1].configure(state='normal' if self.reference is not None else 'disabled');self.buttons[2].configure(state='disabled')
        if self.reference is not None:self.message.set('方块位置已恢复。请手动从上向下轻触方块两侧、保持方块落在板面，停稳后点第2步。')
        if self.gauge is not None:
            self.buttons[0].configure(state='disabled');self.buttons[1].configure(state='disabled');self.buttons[2].configure(state='normal')
            self.message.set('已从原始同步记录恢复有效轻夹测量，无需重夹。保持支撑，稍微张开夹爪后记录第3步。')
        self.details=tk.StringVar(value='所有关节扭矩须关闭。手动轻夹时方块仍落在板面，夹爪从上向下，指垫轻触相对两侧。')
        ttk.Label(root,textvariable=self.details,wraplength=1080).grid(row=5,column=0,sticky='w',padx=14,pady=8)
        self.reader=threading.Thread(target=self.read,daemon=True);self.reader.start()
        threading.Thread(target=self.cameras,daemon=True).start()
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.tick)

    def read(self):
        bus=None
        try:
            bus=student.ReadOnlyStudent(self.robot);save_json(self.args.output/'student_snapshot.json',bus.snapshot)
            while not self.stop.is_set():
                start=time.monotonic();value=bus.sample()
                for joint,q in zip(self.robot['joints'],value['positions']):
                    if not joint['student_range'][0]<=q<=joint['student_range'][1]:raise ValueError(f'ID{joint["id"]}超出配置范围')
                with self.lock:self.history.append(value)
                self.stop.wait(max(0,.05-(time.monotonic()-start)))
        except Exception as exc:self.error=str(exc)
        finally:
            if bus is not None:bus.close()

    def cameras(self):
        try:
            p=NativeCameraPair(self.config,duration=600)
            if self.stop.is_set():p.close();return
            self.pair=p
        except Exception as exc:self.error=str(exc)

    def tick(self):
        if self.stop.is_set():return
        control=self.args.output/'gui_control.json'
        if control.exists():
            processed=control.with_name('gui_control.processed.json');control.replace(processed)
            action=json.loads(processed.read_text()).get('action')
            if action=='close':self.close();return
            if action=='capture_cube':self.capture_cube(show_dialog=False)
        status={}
        try:
            if self.error:raise ValueError(self.error)
            with self.lock:s=self.history[-1] if self.history else None
            if s:self.q.set('只读刻度：'+'  '.join(f'ID{i+1} {q}' for i,q in enumerate(s['positions'])))
            if self.pair:
                self.frames=self.pair.latest();self.poses={}
                for n,f in self.frames.items():
                    if not 0<=time.monotonic_ns()-f['arrival_ns']<150_000_000:raise ValueError('相机帧过期')
                    im=cv2.imdecode(np.frombuffer(f['bytes'],np.uint8),cv2.IMREAD_COLOR);self.images[n]=im
                    view=im.copy()
                    try:
                        if n=='wrist':
                            self.tags=charuco_pose_groups(im,self.intrinsics[n]);pose=self.tags['full']
                            for point in pose['image_points']:cv2.circle(view,tuple(np.rint(point).astype(int)),3,(0,200,0),1)
                        else:pose=board_pose(im,self.intrinsics[n])
                        self.poses[n]=pose
                        status[n]=dict(rms_px=pose['rms_px'],points=pose['points'],method=pose['method'])
                        cv2.putText(view,f'{n} board {pose["rms_px"]:.2f}px / {pose["points"]}pts',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,200,0),1)
                        try:
                            cube=cube_measurement(im,pose,self.intrinsics[n]);b=cube['box'];cv2.rectangle(view,(int(b[0]),int(b[2])),(int(b[1]),int(b[3])),(0,200,255),2)
                        except ValueError:pass
                        if self.gauge is not None and n=='wrist':
                            point,axis,_=local_tool_measurement(im,self.intrinsics[n],self.gauge)
                            self.details.set('视觉测得虚拟夹持点：X %.1f / Y %.1f / Z %.1f mm'%(point[0]*1000,point[1]*1000,point[2]*1000))
                    except ValueError as exc:status[n]={'error':str(exc)}
                    w=max(320,min(520,self.labels[n].winfo_width()-8));h=max(180,self.labels[n].winfo_height()-8);scale=min(w/view.shape[1],h/view.shape[0]);view=cv2.resize(view,(int(view.shape[1]*scale),int(view.shape[0]*scale)))
                    ok,png=cv2.imencode('.png',view)
                    if ok:self.photos[n]=tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode());self.labels[n].configure(image=self.photos[n])
                if time.monotonic()-self.last_status>1:
                    self.last_status=time.monotonic()
                    for n,f in self.frames.items():(self.args.output/f'live_{n}.jpg').write_bytes(f['bytes'])
                    save_json(self.args.output/'gui_status.json',{'message':self.message.get(),'status':status,
                        'timestamp_ns':time.monotonic_ns(),'frame_arrival_ns':{n:f['arrival_ns'] for n,f in self.frames.items()},
                        'student_sample':s,'reader_error':self.error})
        except Exception as exc:
            self.message.set('已停止记录：'+str(exc))
            if 'Native camera stream ended' in str(exc) and self.pair is not None:
                self.pair.close();self.pair=None
                threading.Thread(target=self.cameras,daemon=True).start()
        self.root.after(100,self.tick)

    def sample(self):
        if self.error:raise ValueError(self.error)
        if self.pair is None:raise ValueError('相机未就绪')
        frames=self.pair.latest();now=time.monotonic_ns()
        if set(frames)!={'workspace','wrist'}:raise ValueError('双相机尚未就绪')
        if any(not 0<=now-f['arrival_ns']<150_000_000 for f in frames.values()):raise ValueError('图像过期，未保存')
        if abs(frames['workspace']['arrival_ns']-frames['wrist']['arrival_ns'])>100_000_000:raise ValueError('双路图像时间差超过100ms')
        with self.lock:s=stable_sample(list(self.history),now)
        if any(abs(s['read_end_ns']-f['arrival_ns'])>100_000_000 for f in frames.values()):raise ValueError('图像与关节读数配对超过100ms')
        self.frames=frames
        self.images={n:cv2.imdecode(np.frombuffer(f['bytes'],np.uint8),cv2.IMREAD_COLOR) for n,f in frames.items()}
        return s

    def check_reference(self):
        if self.frozen_external is None:raise ValueError('尚无手外板面基准')
        check=fixed_reference_check(self.images['workspace'],self.intrinsics['workspace'],self.frozen_external['camera_from_board'],self.frozen_pixels)
        if not check['passed']:
            raise ValueError('标定板与手外相机相对位置已变化或纸面变形，请重新记录第1步；像素漂移中位数%.1f'%check['median_pixel_drift'])
        return check

    def save_images(self,folder):
        folder.mkdir()
        for n,f in self.frames.items():(folder/f'{n}.jpg').write_bytes(f['bytes'])

    def capture_cube(self,show_dialog=True):
        try:
            self.sample()
            if self.gauge is not None:raise ValueError('本轮已记录夹持基准，请使用新目录重新测量')
            if (self.args.output/'cube_reference_images').exists():raise ValueError('本轮方块基准已保存，请勿重复记录；重新测量需新目录')
            pose=board_pose(self.images['workspace'],self.intrinsics['workspace'])
            cube=cube_measurement(self.images['workspace'],pose,self.intrinsics['workspace'])
            self.reference=cube['center_board_m'].copy()
            self.frozen_external=pose
            self.frozen_pixels=external_marker_pixels(self.images['workspace'])
            save_json(self.args.output/'cube_reference.json',{'center_board_m':self.reference.tolist(),'fit_rms_px':cube['rms_px'],'size_m':.020,
                'marker_pixels':self.frozen_pixels,'source':'RGB_known20mm_cube_on_board'})
            self.save_images(self.args.output/'cube_reference_images')
            self.message.set('2：手动把夹爪从上向下轻夹方块两侧；方块留在板上且不挪位、不要夹起。停稳后点“记录手动轻夹基准”。')
            self.buttons[1].configure(state='normal')
        except Exception as exc:
            self.message.set('未记录方块：'+str(exc))
            if show_dialog:messagebox.showerror('方块位置未保存',str(exc))

    def capture_contact(self):
        attempt=None;record=None
        try:
            if self.reference is None:raise ValueError('先记录方块位置')
            s=self.sample()
            attempt=self.args.output/f'contact_attempt_{len(list(self.args.output.glob("contact_attempt_*"))):03d}'
            self.save_images(attempt)
            record={'student':s,'frames':{n:{k:v for k,v in f.items() if k!='bytes'} for n,f in self.frames.items()},
                    'accepted':False,'motion_commands_sent':False}
            save_json(attempt/'attempt.json',record)
            from recover_contact_gauge import reconstruct
            if self.args.empty_closed_q6 is None:raise ValueError('需要现场核实空夹闭合读数')
            candidate=reconstruct(attempt,self.robot,self.config,self.intrinsics,self.args.empty_closed_q6)
            candidate['reconstructed_offline']=False
            candidate['intrinsic_provenance']={n:str(getattr(self.args,n+'_intrinsics')) for n in ('workspace','wrist')}
            rigid=candidate['rigid_consistency']
            record.update(accepted=True,rigid_consistency=rigid,corner_detection=candidate['corner_detection'])
            save_json(attempt/'attempt.json',record)
            candidate['source_original_accepted']=True
            candidate['input_hashes'][str(attempt/'attempt.json')]=hashlib.sha256((attempt/'attempt.json').read_bytes()).hexdigest()
            self.gauge=candidate
            self.reference=np.asarray(candidate['cube_reference_board_m'])
            self.frozen_external={'camera_from_board':np.asarray(candidate['frozen_external_camera_from_board'])}
            self.frozen_pixels=candidate['frozen_external_marker_pixels']
            save_json(self.args.output/'contact_gauge.json',self.gauge);self.save_images(self.args.output/'manual_contact_images')
            self.message.set('3：保持支撑，手动张开夹爪到方块两侧各留几毫米，方块仍留原处；停稳后点“记录手动张开位置”。')
            self.buttons[2].configure(state='normal');self.buttons[1].configure(state='disabled')
        except Exception as exc:
            if attempt is not None and record is not None:record['error']=str(exc);save_json(attempt/'attempt.json',record)
            self.message.set('未记录轻夹基准：'+str(exc));messagebox.showerror('轻夹基准未保存',str(exc))

    def capture_open(self):
        try:
            if self.gauge is None:raise ValueError('先记录手动轻夹基准')
            require_consistent_gauge(self.gauge)
            s=self.sample();open_q6=s['positions'][5]
            try:fixed=self.check_reference()
            except ValueError as exc:fixed={'passed':False,'diagnostic_only':True,'error':str(exc)}
            if open_q6<self.gauge['contact_q6']+25:raise ValueError('张开量不足或方向不符，先核对实际开口')
            result=dict(self.gauge,open_q6=open_q6,open_raw=s['positions'],fixed_reference_at_open=fixed,
                robot_config=self.robot,cameras_config=self.config,intrinsics=self.intrinsics,
                intrinsic_provenance={'workspace':str(self.args.workspace_intrinsics),'wrist':str(self.args.wrist_intrinsics)},
                measured_frame='printed_board_up',physical_grasp_verified=False,deployment_ready=False)
            save_json(self.args.output/'local_visual_gauge.json',result);self.save_images(self.args.output/'manual_open_images')
            self.message.set('局部基准已保存。仍无电动动作；请保持支撑，等待空载使能与保持测试。')
            self.buttons[2].configure(state='disabled');messagebox.showinfo('基准已保存','三步测量完成，已生成local_visual_gauge.json。程序仍只读。')
        except Exception as exc:self.message.set('未记录张开位置：'+str(exc));messagebox.showerror('张开位置未保存',str(exc))

    def close(self):
        self.stop.set();self.reader.join(timeout=2)
        if self.pair:self.pair.close()
        self.root.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',action='store_true')
    p.add_argument('--robot-config',type=Path,default=ROOT/'configs/robot.local.json');p.add_argument('--cameras-config',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json')
    p.add_argument('--workspace-intrinsics',type=Path,required=True);p.add_argument('--wrist-intrinsics',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cube-reference',type=Path,help='恢复已成功保存的方块位置和原始图像')
    p.add_argument('--contact-gauge',type=Path,help='恢复已通过离线检查的同步轻夹基准，仅需记录张开量')
    p.add_argument('--empty-closed-q6',type=int,help='已现场核实的空夹闭合读数；轻夹20mm方块时必须明显张开')
    a=p.parse_args()
    if a.cube_reference and a.contact_gauge:raise ValueError('不能同时恢复两个不同阶段的基准')
    if not a.hardware:raise ValueError('默认不打开硬件，需显式--hardware')
    if a.output.exists():raise ValueError('输出已存在，拒绝覆盖')
    a.output.mkdir(parents=True)
    root=tk.Tk();App(root,a);root.mainloop()


if __name__=='__main__':main()
