#!/usr/bin/env python3
"""Camera-only guided ChArUco collection with live framing feedback. No motors."""
import argparse
import base64
import json
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from calibrate_grasp_cameras import ROOT, board, detect, save_json, fit_intrinsics
sys.path.insert(0,str(ROOT/'scripts/collection'))
from native_camera_pair import NativeCameraPair


def framing(image, found):
    if found is None: return None,'角点不足：让完整图案入画、停稳、避免反光'
    obj,uv=found
    H,_=cv2.findHomography(obj[:,:2],uv,0)
    if H is None:return None,'角点几何无效'
    outer=cv2.perspectiveTransform(np.array([[[0.,0.],[.16,0.],[.16,.14],[0.,.14]]],np.float32),H)[0]
    h,w=image.shape[:2]
    if not (np.all(outer[:,0]>5) and np.all(outer[:,0]<w-5) and np.all(outer[:,1]>5) and np.all(outer[:,1]<h-5)):
        return None,'图案超出画面：请远离相机或移到中央'
    area=abs(cv2.contourArea(outer))/(w*h)
    if area<.06:return None,'图案太小：稍微靠近相机'
    if len(uv)<20:return None,'至少需20个角点：请停稳并减小倾斜'
    return outer,'取景合格：缓慢换位置、距离和倾斜'


class App:
    def __init__(self,root,args):
        self.root,self.args=root,args
        self.pair=None;self.error=None;self.closed=False;self.active=None
        self.last_save=0.;self.previous={};self.history={n:[] for n in ('workspace','wrist')}
        self.count={n:0 for n in self.history};self.photos={};self.last_sequence={}
        self.target={n:25 for n in self.history}
        self.last_status=0.;self.auto_started=False
        self.desired=None
        if args.resume:
            for folder in sorted(args.output.glob('[0-9][0-9][0-9]')):
                selected=json.loads((folder/'selection.json').read_text())
                name=selected['selected_camera'];image=cv2.imread(str(folder/f'{name}.jpg'))
                found=detect(image,20.);outer,_=framing(image,found)
                if outer is None:raise ValueError(f'已有样本几何不完整：{folder}')
                self.count[name]+=1
                self.history[name].append(outer/np.array([image.shape[1],image.shape[0]]))
        root.title('实机相机标定 · 仅相机，无机械臂运动')
        root.geometry('1120x720');root.minsize(850,600)
        root.columnconfigure(0,weight=1);root.rowconfigure(2,weight=1)
        ttk.Label(root,text='相机内参标定 · 只拍摄，不驱动机械臂',font=('',20)).grid(row=0,column=0,sticky='w',padx=16,pady=12)
        self.instruction=tk.StringVar(value='正在按USB唯一ID连接双相机……')
        ttk.Label(root,textvariable=self.instruction,wraplength=1050).grid(row=1,column=0,sticky='w',padx=16)
        views=ttk.Frame(root);views.grid(row=2,column=0,sticky='nsew',padx=12,pady=8)
        views.rowconfigure(0,weight=1)
        self.labels={};self.status={}
        for i,(name,title) in enumerate((('workspace','手外相机'),('wrist','学生手上相机'))):
            views.columnconfigure(i,weight=1)
            panel=ttk.LabelFrame(views,text=title);panel.grid(row=0,column=i,sticky='nsew',padx=4)
            panel.columnconfigure(0,weight=1);panel.rowconfigure(0,weight=1)
            label=ttk.Label(panel,anchor='center');label.grid(row=0,column=0,sticky='nsew')
            self.labels[name]=label;self.status[name]=tk.StringVar(value='等待画面')
            ttk.Label(panel,textvariable=self.status[name],wraplength=490).grid(row=1,column=0,sticky='w',padx=8,pady=8)
        controls=ttk.Frame(root);controls.grid(row=3,column=0,sticky='ew',padx=16,pady=8)
        self.flat=tk.BooleanVar(value=args.flat_board_confirmed)
        ttk.Checkbutton(controls,text='标定纸已贴平硬板，实测格长20mm；不移动相机或机械臂',variable=self.flat).pack(side='top',anchor='w')
        buttons=ttk.Frame(controls);buttons.pack(side='top',fill='x',pady=10)
        for label,action in [('采集手外',lambda:self.start('workspace')),('采集手上',lambda:self.start('wrist')),
                             ('暂停',self.pause),('计算内参',self.fit),('关闭',self.close)]:
            ttk.Button(buttons,text=label,command=action).pack(side='left',padx=5)
        ttk.Label(root,text='绿色边框才保存。覆盖不足时再次点击对应采集按钮可补15张；请把图案移到画面左上/右上/左下/右下。').grid(row=4,column=0,sticky='w',padx=16,pady=8)
        self.detail=tk.StringVar(value=str(args.output))
        ttk.Label(root,textvariable=self.detail,wraplength=1050).grid(row=5,column=0,sticky='w',padx=16,pady=8)
        root.protocol('WM_DELETE_WINDOW',self.close)
        threading.Thread(target=self.connect,daemon=True).start()
        root.after(100,self.tick)
        save_json(args.output/'gui_process.json',{'pid':__import__('os').getpid()})

    def connect(self):
        try:
            config=json.loads(self.args.cameras_config.read_text())
            self.pair=NativeCameraPair(config,duration=600)
            if self.closed:self.pair.close();return
            save_json(self.args.output/'cameras_resolved.json',dict(config,capture_backend='native',
                pixel_geometry='full_frame_resized_before_rotation',printed_square_mm=20.,
                flat_board_confirmed_by_operator=self.args.flat_board_confirmed))
        except Exception as exc:self.error=str(exc)

    def start(self,name):
        if not self.flat.get():self.instruction.set('请先将标定纸贴平硬板并勾选确认');return
        self.active=name
        self.desired=name
        self.target[name]=25 if self.count[name]<25 else self.count[name]+15
        self.instruction.set(('正在采集手外：' if name=='workspace' else '正在采集手上：')+
            f'完整图案入画，放到画面四周、远近和倾斜；本轮采到{self.target[name]}张自动暂停。')

    def pause(self):
        self.active=None;self.desired=None;self.instruction.set('已暂停保存，预览继续；可切换相机或计算内参。')

    def tick(self):
        if self.closed:return
        try:
            if self.error:raise RuntimeError(self.error)
            if self.pair is None:self.root.after(100,self.tick);return
            control=self.args.output/'gui_control.json'
            if control.exists():
                command=json.loads(control.read_text())
                control.rename(self.args.output/f'gui_control_processed_{time.time_ns()}.json')
                if command['action']=='pause':self.pause()
                elif command['action']=='close':self.close();return
                elif command['action']=='collect' and command['camera'] in self.history:self.start(command['camera'])
            if self.args.start_camera and not self.auto_started:
                self.start(self.args.start_camera);self.auto_started=True
            frames=self.pair.latest()
            for name,frame in frames.items():
                if self.last_sequence.get(name)==frame['sequence']:continue
                self.last_sequence[name]=frame['sequence']
                image=cv2.imdecode(np.frombuffer(frame['bytes'],np.uint8),cv2.IMREAD_COLOR)
                found=detect(image,20.);outer,message=framing(image,found)
                targets=np.array([[.30,.28],[.70,.28],[.30,.72],[.70,.72]])
                occupied=np.zeros(4,dtype=int)
                for signature in self.history[name]:
                    center=signature.mean(axis=0)
                    if np.all(np.abs(center-.5)>.08):occupied[np.argmin(np.linalg.norm(targets-center,axis=1))]+=1
                target=targets[np.argmin(occupied)]
                on_target=False
                if outer is not None:
                    center=(outer/np.array([image.shape[1],image.shape[0]])).mean(axis=0)
                    on_target=np.max(np.abs(center-target))<.035
                    if self.active==name and not on_target:
                        delta=target-center
                        move=('向右' if delta[0]>.035 else '向左' if delta[0]<-.035 else '')+('向下' if delta[1]>.035 else '向上' if delta[1]<-.035 else '')
                        message=f'绿色点是棋盘格中心：请{move}移到红圈'
                fresh=0<=time.monotonic_ns()-frame['arrival_ns']<150_000_000
                if not fresh:message='画面过期：暂停保存'
                if self.active==name and self.flat.get() and outer is not None and on_target and fresh and time.monotonic()-self.last_save>=.8:
                    signature=outer/np.array([image.shape[1],image.shape[0]])
                    new=all(np.sqrt(np.mean((signature-old)**2))>.025 for old in self.history[name])
                    if new:
                        index=sum(self.count.values());folder=self.args.output/f'{index:03d}';folder.mkdir()
                        for stream,f in frames.items():(folder/f'{stream}.jpg').write_bytes(f['bytes'])
                        save_json(folder/'timing.json',{n:{k:v for k,v in f.items() if k!='bytes'} for n,f in frames.items()})
                        save_json(folder/'selection.json',{'selected_camera':name,'flat_board_confirmed':True,'measured_square_mm':20.})
                        self.count[name]+=1;self.history[name].append(signature);self.last_save=time.monotonic()
                        if self.count[name]>=self.target[name]:self.pause()
                    else:message='这个姿态已采过：换位置、距离或倾斜'
                canvas=image.copy()
                if self.active==name:
                    cv2.circle(canvas,tuple((target*np.array([image.shape[1],image.shape[0]])).astype(int)),14,(0,0,255),2)
                if found is not None:
                    for point in found[1]:cv2.circle(canvas,tuple(np.rint(point).astype(int)),3,(0,200,255),-1)
                if outer is not None:cv2.polylines(canvas,[np.rint(outer).astype(np.int32)],True,(0,220,0),2)
                if outer is not None:
                    cv2.circle(canvas,tuple(np.rint(outer.mean(axis=0)).astype(int)),6,(0,220,0),-1)
                width=max(320,min(520,self.labels[name].winfo_width()-8));height=int(width*canvas.shape[0]/canvas.shape[1])
                canvas=cv2.resize(canvas,(width,height));ok,encoded=cv2.imencode('.png',canvas)
                if ok:
                    self.photos[name]=tk.PhotoImage(data=base64.b64encode(encoded.tobytes()).decode())
                    self.labels[name].configure(image=self.photos[name])
                spread=np.std([s.mean(axis=0) for s in self.history[name]],axis=0)*100 if self.history[name] else [0.,0.]
                self.status[name].set(f'有效保存 {self.count[name]}/{self.target[name]} · 角点 {0 if found is None else len(found[0])} · 位置变化 X {spread[0]:.1f}% / Y {spread[1]:.1f}%（目标各8%）\n{message}')
            self.detail.set(f'手外 {self.count["workspace"]} 张 · 手上 {self.count["wrist"]} 张 | {self.args.output}')
            if time.monotonic()-self.last_status>1.:
                self.last_status=time.monotonic()
                for name,f in frames.items():(self.args.output/f'live_{name}.jpg').write_bytes(f['bytes'])
                save_json(self.args.output/'gui_status.json',{'count':self.count,'active':self.active,
                    'instruction':self.instruction.get(),'timestamp_ns':time.monotonic_ns(),
                    'frame_arrival_ns':{n:f['arrival_ns'] for n,f in frames.items()},'error':None,
                    'camera_status':{n:v.get() for n,v in self.status.items()}})
        except Exception as exc:
            if self.pair is not None and 'Native camera stream ended' in str(exc) and self.pair.process.poll()==0:
                old=self.pair;self.pair=None
                self.instruction.set('相机时段到期，正在按相同USB身份恢复；已保存照片保留。')
                def reconnect():
                    old.close();self.connect()
                    self.active=self.desired
                threading.Thread(target=reconnect,daemon=True).start()
            else:
                self.active=None;self.instruction.set('已停止保存：'+str(exc))
            save_json(self.args.output/'gui_status.json',{'count':self.count,'active':self.active,
                'instruction':self.instruction.get(),'timestamp_ns':time.monotonic_ns(),'error':str(exc)})
        self.root.after(100,self.tick)

    def fit(self):
        self.pause();messages=[]
        config=json.loads((self.args.output/'cameras_resolved.json').read_text())
        for name in ('workspace','wrist'):
            views=[]
            for folder in sorted(self.args.output.glob('[0-9][0-9][0-9]')):
                selected=json.loads((folder/'selection.json').read_text())
                if selected['selected_camera']!=name:continue
                found=detect(cv2.imread(str(folder/f'{name}.jpg')),20.)
                if found is not None:views.append(found)
            if len(views)<15:messages.append(f'{name}仅{len(views)}张，还需补采');continue
            try:
                result=fit_intrinsics(views,(640,480))
                result.update(kind='physical_camera_intrinsics_candidate',measured_square_mm=20.,
                    printed_scale_confirmed=True,flat_board_confirmed_by_operator=True,
                    camera=next(c for c in config['cameras'] if c['name']==name),
                    capture_backend='native',pixel_geometry='full_frame_resized_before_rotation')
                path=self.args.output/f'{name}_intrinsics_{time.time_ns()}.json';save_json(path,result)
                messages.append(f'{name} '+('通过' if result['quality_gate_passed'] else '需补采：'+','.join(result['quality_gate_issues']))+
                    f'，RMS={result["train_rms_px"]:.3f}px')
            except Exception as exc:messages.append(f'{name}计算失败：{exc}')
        self.instruction.set('；'.join(messages))

    def close(self):
        self.closed=True
        if self.pair is not None:self.pair.close()
        self.root.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras-config',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--flat-board-confirmed',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--start-camera',choices=('workspace','wrist'))
    args=p.parse_args()
    if args.output.exists() and not args.resume:raise ValueError('输出目录已存在，拒绝覆盖')
    if args.resume:
        old=json.loads((args.output/'cameras_resolved.json').read_text())
        current=json.loads(args.cameras_config.read_text())
        if old['cameras']!=current['cameras']:raise ValueError('恢复采集的相机配置发生变化')
    else:args.output.mkdir(parents=True)
    root=tk.Tk();App(root,args);root.mainloop()


if __name__=='__main__':main()
