#!/usr/bin/env python3
"""Desktop teacher-readonly dual-camera collection UI. Defaults to synthetic mode."""
import argparse
import importlib.util
import math
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path

spec=importlib.util.spec_from_file_location('gui_session',Path(__file__).with_name('teacher_session.py'))
backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
ROOT=backend.ROOT


def fit_preview_size(width, height, available_width, available_height):
    """Fit without cropping; preview size must never determine the window layout."""
    if min(width,height,available_width,available_height)<=0:
        raise ValueError('预览尺寸必须大于0')
    scale=min(available_width/width,available_height/height)
    return max(1,int(width*scale)),max(1,int(height*scale))
MODE_LABELS = {'simulate':'模拟测试（不连接摄像头）', 'hardware':'真实采集（教师只读＋双相机）'}


def mode_code(value):
    if value in MODE_LABELS: return value
    for code,label in MODE_LABELS.items():
        if value == label: return code
    raise ValueError('未知采集模式')


def source_hint(mode):
    return ('模拟测试画面 · 非真实摄像头 · 保存的数据不用于真实示教训练'
            if mode == 'simulate' else
            '真实采集模式 · 教师端只读＋两台USB相机 · 不连接或驱动学生端')


class Worker:
    """The only thread allowed to touch serial/camera/episode resources."""
    def __init__(self):
        self.commands=queue.Queue()
        self.events=queue.Queue()
        self.lock=threading.Lock()
        self.current={'status':'disconnected','connected':False,'frames':{},'history':[]}
        self.done=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def send(self,command,*args): self.commands.put((command,args))
    def snapshot(self):
        with self.lock:return dict(self.current)

    def run(self):
        session=backend.Session()
        try:
            closing=False
            while not closing:
                start=time.monotonic()
                try:
                    command,args=self.commands.get_nowait()
                    try:
                        if command=='close':session.disconnect();closing=True
                        elif command=='connect':session.connect(*args)
                        elif command=='disconnect':session.disconnect()
                        elif command=='start':session.start(*args)
                        elif command=='stop':session.stop()
                        elif command=='label':
                            path=session.label(*args);self.events.put(('saved',str(path)))
                    except Exception as exc:
                        session.error=str(exc)
                        self.events.put(('error',str(exc)))
                    finally:self.events.put(('command_done',command))
                except queue.Empty:pass
                if not closing and session.connected:
                    try:session.tick()
                    except Exception as exc:
                        session.fail(exc);self.events.put(('error',str(exc)))
                with self.lock:self.current=session.snapshot()
                if not closing:
                    period=1/(session.rate if session.recording else 15)
                    time.sleep(max(0,period-(time.monotonic()-start)))
        except Exception as exc:self.events.put(('error',str(exc)))
        finally:
            try:session.disconnect()
            except Exception as exc:self.events.put(('error',str(exc)))
            with self.lock:self.current=session.snapshot()
            self.done.set()


class App:
    def __init__(self,root,mode='simulate'):
        self.root=root;root.title('双视角示教采集 · 教师端只读')
        screen_w,screen_h=root.winfo_screenwidth(),root.winfo_screenheight()
        width,height=min(1280,max(640,screen_w-80)),min(860,max(480,screen_h-110))
        root.geometry(f'{width}x{height}+30+30')
        root.minsize(min(960,width),min(640,height))
        self.worker=Worker();self.busy=False;self.closing=False;self.retake=False
        self.photos={};self.sequences={};self.latest={};self.last_status=None
        self.mode=tk.StringVar(value=MODE_LABELS[mode]);self.task=tk.StringVar(value='pick_and_place')
        self.duration=tk.StringVar(value='30');self.rate=tk.StringVar(value='20')
        self.robot_config=tk.StringVar(value=str(ROOT/'configs/robot.local.json'))
        self.camera_config=tk.StringVar(value=str(ROOT/'configs/cameras.local.json'))
        self.output=tk.StringVar(value=str(ROOT/'data/demonstrations'))
        self.confirm=tk.BooleanVar(value=False)
        self.status=tk.StringVar(value='未连接 · 默认模拟模式，不访问硬件')
        self.stats=tk.StringVar(value='就绪后先核对双视角，再开始录制')
        self.path=tk.StringVar(value='尚未创建episode')
        self.source=tk.StringVar(value=source_hint(mode))
        self.create_ui()
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda event:self.stop())
        root.after(80,self.refresh)

    def create_ui(self):
        style=ttk.Style(self.root);style.theme_use('clam')
        style.configure('TFrame',background='#f1f5f9');style.configure('TLabel',background='#f1f5f9',foreground='#172033')
        style.configure('Title.TLabel',font=('Helvetica',22,'bold'))
        style.configure('Card.TLabelframe',background='#f1f5f9',padding=10)
        style.configure('TButton',padding=(12,8));style.configure('Accent.TButton',background='#2563eb',foreground='white')
        main=ttk.Frame(self.root,padding=12);main.pack(fill='both',expand=True)
        self.main=main
        main.columnconfigure(0,weight=1)
        main.rowconfigure(5,weight=1,minsize=0)
        ttk.Label(main,text='双视角 · 教师示教采集',style='Title.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Label(main,text='只读教师端  /  不连接学生端  /  不写扭矩、目标或PID').grid(row=1,column=0,sticky='w',pady=(2,6))
        config=ttk.LabelFrame(main,text='连接与录制设置',style='Card.TLabelframe');config.grid(row=2,column=0,sticky='ew')
        self.editors=[]
        labels=[('模式',self.mode),('任务',self.task),('时长 / 秒',self.duration),('采样 / Hz',self.rate)]
        for col,(text,var) in enumerate(labels):
            ttk.Label(config,text=text).grid(row=0,column=col*2,padx=4,sticky='w')
            if col==0:
                entry=ttk.Combobox(config,textvariable=var,values=tuple(MODE_LABELS.values()),state='readonly',width=25)
            else:entry=ttk.Entry(config,textvariable=var,width=22 if col==1 else 8)
            entry.grid(row=0,column=col*2+1,padx=5,sticky='ew');self.editors.append(entry)
        self.paths_visible=tk.BooleanVar(value=False)
        self.paths_toggle=ttk.Checkbutton(config,text='展开配置路径 / 输出目录',variable=self.paths_visible,command=self.toggle_paths)
        self.paths_toggle.grid(row=1,column=0,columnspan=8,sticky='w',pady=(4,0))
        self.paths_frame=ttk.Frame(config)
        self.paths_frame.grid(row=2,column=0,columnspan=8,sticky='ew')
        self.paths_frame.columnconfigure(1,weight=1)
        for row,(text,var) in enumerate((('机器人配置',self.robot_config),('双相机配置',self.camera_config),('输出目录',self.output))):
            ttk.Label(self.paths_frame,text=text).grid(row=row,column=0,sticky='w',pady=2)
            entry=ttk.Entry(self.paths_frame,textvariable=var)
            entry.grid(row=row,column=1,sticky='ew',padx=5)
            button=ttk.Button(self.paths_frame,text='选择…',command=lambda v=var,d=row==2:self.choose(v,d))
            button.grid(row=row,column=2,padx=5);self.editors.extend((entry,button))
        self.paths_frame.grid_remove()
        for col in (1,3,5,7):config.columnconfigure(col,weight=1)
        bar=ttk.Frame(main);bar.grid(row=3,column=0,sticky='ew',pady=6)
        self.connect_button=ttk.Button(bar,text='连接 / 开始预览',command=self.connect);self.connect_button.pack(side='left')
        self.disconnect_button=ttk.Button(bar,text='断开连接',command=self.disconnect);self.disconnect_button.pack(side='left',padx=8)
        ttk.Label(bar,textvariable=self.status).pack(side='left',padx=10)
        self.source_label=tk.Label(main,textvariable=self.source,bg='#fff3cd',fg='#92400e',font=('Helvetica',12,'bold'),anchor='w',padx=8,pady=4,wraplength=850)
        self.source_label.grid(row=4,column=0,sticky='ew',pady=(0,6))
        self.views_frame=views=ttk.Frame(main,height=1)
        views.grid(row=5,column=0,sticky='nsew')
        views.grid_propagate(False)
        self.views={};self.view_labels={};self.watermarks={};self.image_items={};self.placeholder_items={}
        for col,(name,title) in enumerate((('workspace','手外 · WORKSPACE'),('wrist','手上 · WRIST'))):
            card=ttk.LabelFrame(views,text=title,style='Card.TLabelframe');card.grid(row=0,column=col,sticky='nsew',padx=(0,8) if col==0 else (8,0))
            card.rowconfigure(0,weight=1,minsize=0);card.columnconfigure(0,weight=1)
            card.grid_propagate(False)
            label=tk.Canvas(card,bg='#111827',width=1,height=1,highlightthickness=0)
            label.grid(row=0,column=0,sticky='nsew');self.views[name]=label
            self.image_items[name]=label.create_image(0,0,anchor='center')
            self.placeholder_items[name]=label.create_text(0,0,text='等待画面',fill='#94a3b8')
            label.bind('<Configure>',lambda event,n=name:self.position_preview(n))
            watermark=tk.Label(label,text='模拟测试画面\n非真实摄像头',bg='#111827',fg='#fbbf24',font=('Helvetica',18,'bold'),padx=15,pady=10)
            self.watermarks[name]=watermark
            var=tk.StringVar(value='未连接');self.view_labels[name]=var
            ttk.Label(card,textvariable=var).grid(row=1,column=0,sticky='w',pady=(4,0))
            views.columnconfigure(col,weight=1)
        views.rowconfigure(0,weight=1,minsize=0)
        self.footer=footer=ttk.Frame(main)
        footer.grid(row=6,column=0,sticky='ew',pady=(6,0))
        joint=ttk.Frame(footer);joint.pack(fill='x',pady=(0,4))
        ttk.Label(joint,text='教师六轴原始刻度').pack(side='left',padx=(0,12))
        self.joints=[]
        for i in range(6):
            var=tk.StringVar(value=f'ID{i+1}  —');self.joints.append(var)
            ttk.Label(joint,textvariable=var,font=('Menlo',13)).pack(side='left',expand=True)
        self.check=ttk.Checkbutton(footer,text='已复位：夹爪张开、物体就位、双视角正确；只手动操作教师端',variable=self.confirm)
        self.check.pack(anchor='w',pady=(2,8))
        self.controls=controls=ttk.Frame(footer);controls.pack(fill='x')
        self.start_button=ttk.Button(controls,text='● 开始采集',style='Accent.TButton',command=self.start)
        self.stop_button=ttk.Button(controls,text='■ 停止采集  Esc',command=self.stop)
        self.save_success=ttk.Button(controls,text='保存 · 成功',command=lambda:self.label('success'))
        self.save_failure=ttk.Button(controls,text='保存 · 失败',command=lambda:self.label('failure'))
        self.discard_button=ttk.Button(controls,text='丢弃本条',command=lambda:self.label('discard'))
        self.retake_button=ttk.Button(controls,text='丢弃并准备重录',command=self.prepare_retake)
        self.action_buttons=(self.start_button,self.stop_button,self.retake_button,
                             self.save_success,self.save_failure,self.discard_button)
        for index,button in enumerate(self.action_buttons):
            button.grid(row=index//3,column=index%3,sticky='ew',padx=(0,6),pady=2)
        for col in range(3):controls.columnconfigure(col,weight=1,uniform='actions')
        ttk.Label(footer,textvariable=self.stats,font=('Menlo',11)).pack(anchor='w',pady=(4,2))
        self.path_label=ttk.Label(footer,textvariable=self.path,wraplength=900)
        self.path_label.pack(anchor='w',fill='x')
        ttk.Label(footer,text='复位 → 确认 → 开始 → 完成抓放 → 停止 → 标记保存；停止读取不自动复位或卸力。',wraplength=900).pack(anchor='w',pady=(4,0))
        self.log_visible=tk.BooleanVar(value=False)
        ttk.Checkbutton(footer,text='显示运行日志',variable=self.log_visible,command=self.toggle_log).pack(anchor='w')
        self.log=tk.Text(footer,height=3,bg='#e2e8f0',fg='#334155',relief='flat',font=('Menlo',10),state='disabled')
        main.bind('<Configure>',self.resize_text)

    def toggle_paths(self):
        if self.paths_visible.get():self.paths_frame.grid()
        else:self.paths_frame.grid_remove()

    def toggle_log(self):
        if self.log_visible.get():self.log.pack(fill='x',pady=(4,0))
        else:self.log.pack_forget()

    def resize_text(self,event):
        width=max(100,event.width-20)
        self.source_label.configure(wraplength=width)
        self.path_label.configure(wraplength=width)

    def position_preview(self,name):
        canvas=self.views[name]
        x,y=canvas.winfo_width()/2,canvas.winfo_height()/2
        canvas.coords(self.image_items[name],x,y)
        canvas.coords(self.placeholder_items[name],x,y)

    def clear_preview(self,name):
        canvas=self.views[name]
        canvas.itemconfigure(self.image_items[name],image='')
        canvas.itemconfigure(self.placeholder_items[name],text='未连接 / 已停止预览')
        self.position_preview(name)

    def note(self,text):
        self.log.configure(state='normal');self.log.insert('end',time.strftime('%H:%M:%S')+'  '+text+'\n');self.log.see('end');self.log.configure(state='disabled')

    def choose(self,var,directory):
        name=filedialog.askdirectory() if directory else filedialog.askopenfilename(filetypes=[('JSON','*.json')])
        if name:var.set(name)

    def command(self,name,*args):
        if self.busy:return
        self.busy=True;self.worker.send(name,*args)

    def connect(self):
        mode=mode_code(self.mode.get())
        if mode=='hardware' and not messagebox.askokcancel('只读连接确认','将打开教师端串口与两台USB相机。请关闭其他采集程序，并确认教师端已供电、扭矩关闭。\n不会连接学生端或改变硬件参数。'):return
        self.command('connect',{'mode':mode,'config':self.robot_config.get(),'cameras_config':self.camera_config.get()})
        self.status.set('正在连接，请稍候…')

    def disconnect(self):self.command('disconnect')
    def start(self):
        try:
            if not self.confirm.get():raise ValueError('请先核对并勾选复位/视角确认')
            self.command('start',self.task.get(),self.output.get(),float(self.duration.get()),float(self.rate.get()),True)
            self.confirm.set(False)
        except ValueError as exc:messagebox.showwarning('无法开始',str(exc))
    def stop(self):
        if self.latest.get('status')=='recording':self.command('stop')
    def label(self,label):
        if label=='discard' and not messagebox.askyesno('丢弃本条','标记为discarded并保留文件，不再作为成功演示。继续？'):return
        self.command('label',label)
    def prepare_retake(self):
        if messagebox.askyesno('准备重录','丢弃当前episode。请手动复位后重新确认、点击开始；不会自动运动或自动录制。'):
            self.retake=True;self.command('label','discard')

    def display_frame(self,name,frame):
        canvas=self.views[name]
        width,height=max(1,canvas.winfo_width()-8),max(1,canvas.winfo_height()-8)
        key=(frame['sequence'],frame['arrival_ns'],width,height)
        if self.sequences.get(name)==key:return
        if frame['extension']=='ppm':
            raw=tk.PhotoImage(master=self.root,data=frame['bytes'],format='PPM')
            scale=min(width/raw.width(),height/raw.height())
            photo=raw.zoom(max(1,int(scale))) if scale>=1 else raw.subsample(max(1,int(math.ceil(1/scale))))
        else:
            import cv2
            import numpy as np
            image=cv2.imdecode(np.frombuffer(frame['bytes'],dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise ValueError('预览图像解码失败')
            h,w=image.shape[:2]
            image=cv2.resize(image,fit_preview_size(w,h,width,height))
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            header=f'P6\n{image.shape[1]} {image.shape[0]}\n255\n'.encode()
            photo=tk.PhotoImage(master=self.root,data=header+image.tobytes(),format='PPM')
        self.photos[name]=photo;self.sequences[name]=key
        canvas.itemconfigure(self.image_items[name],image=photo)
        canvas.itemconfigure(self.placeholder_items[name],text='')
        self.position_preview(name)

    def refresh(self):
        try:
            while True:
                kind,value=self.worker.events.get_nowait()
                if kind=='command_done':self.busy=False
                elif kind=='error':self.note('错误：'+value);self.status.set('错误：'+value)
                elif kind=='saved':
                    self.note('已保存：'+value)
                    if self.retake:self.confirm.set(False);self.note('请先手动复位，再勾选确认并开始。');self.retake=False
        except queue.Empty:pass
        snapshot=self.worker.snapshot();self.latest=snapshot
        status=snapshot['status'];connected=snapshot.get('connected',False)
        if not self.busy:
            names={'disconnected':'未连接','ready':'预览就绪','recording':'正在录制','review':'待标记 / 未保存'}
            self.status.set(('模拟 · ' if snapshot.get('mode')=='simulate' else '教师只读 · ')+names.get(status,status))
            if snapshot.get('error'):self.status.set('错误：'+snapshot['error'])
        current_mode=snapshot.get('mode') if connected else mode_code(self.mode.get())
        self.source.set(source_hint(current_mode))
        self.source_label.configure(bg='#fff3cd' if current_mode=='simulate' else '#dcfce7',fg='#92400e' if current_mode=='simulate' else '#166534')
        self.save_success.configure(text='保存 · 模拟成功' if snapshot.get('mode')=='simulate' else '保存 · 成功')
        self.save_failure.configure(text='保存 · 模拟失败' if snapshot.get('mode')=='simulate' else '保存 · 失败')
        now=time.monotonic_ns()
        for name in backend.r.NAMES:
            frame=snapshot.get('frames',{}).get(name)
            if frame:
                try:self.display_frame(name,frame)
                except Exception as exc:self.view_labels[name].set(str(exc));continue
                if snapshot.get('mode')=='simulate':
                    self.watermarks[name].place(relx=.5,rely=.5,anchor='center')
                else:self.watermarks[name].place_forget()
                age=(now-frame['arrival_ns'])/1e6
                self.view_labels[name].set(f'帧 {frame["sequence"]} · 预览帧龄 {age:.0f}ms'+(' · 已过期' if age>150 else ''))
            else:
                self.watermarks[name].place_forget()
                self.clear_preview(name)
                self.photos.pop(name,None);self.sequences.pop(name,None);self.view_labels[name].set('无有效画面')
        for i,var in enumerate(self.joints):
            positions=snapshot.get('positions');var.set(f'ID{i+1}  {positions[i]}' if positions and connected else f'ID{i+1}  —')
        self.stats.set(f'采样约 {snapshot.get("sample_hz",0):.1f} Hz  |  已落盘 {snapshot.get("frame_count",0)} 组  |  录制 {snapshot.get("elapsed",0):.1f}s  |  已保存 {len(snapshot.get("history",[]))} 条')
        self.path.set(snapshot.get('episode') or '尚未创建episode / 上条已标记')
        def enabled(widget,yes):widget.configure(state='normal' if yes else 'disabled')
        enabled(self.connect_button,not connected and not self.busy and not self.closing)
        enabled(self.disconnect_button,connected and not self.busy)
        enabled(self.start_button,status=='ready' and not self.busy)
        enabled(self.stop_button,status=='recording' and not self.busy)
        for button in (self.save_success,self.save_failure):enabled(button,status=='review' and not snapshot.get('aborted') and not self.busy)
        for button in (self.discard_button,self.retake_button):enabled(button,status=='review' and not self.busy)
        for editor in self.editors:
            state='disabled' if connected or status=='review' or self.busy else ('readonly' if isinstance(editor,ttk.Combobox) else 'normal')
            editor.configure(state=state)
        if status!=self.last_status:
            self.note('状态：'+status);self.last_status=status
        if self.closing and self.worker.done.is_set():self.root.destroy();return
        self.root.after(80,self.refresh)

    def close(self):
        if self.closing:return
        if self.latest.get('status') in ('recording','review') and not messagebox.askyesno('退出采集','当前数据将保留为.partial待审核，不自动标记成功。确定退出？'):return
        self.closing=True;self.status.set('正在关闭设备…');self.worker.send('close')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('simulate','hardware'),default='simulate')
    p.add_argument('--smoke-ui',action='store_true',help='纯模拟UI自测，约4秒后自动关闭，不打开硬件')
    args=p.parse_args()
    if args.smoke_ui and args.mode!='simulate':p.error('UI自测只允许simulate')
    root=tk.Tk();app=App(root,args.mode)
    if args.smoke_ui:
        def smoke():
            import tempfile
            app.output.set(tempfile.mkdtemp(prefix='robot_gui_smoke_'))
            app.duration.set('1');app.connect()
            def wait_ready():
                if app.latest.get('status')=='ready' and not app.busy:
                    app.confirm.set(True);app.start();root.after(1600,finish)
                else:root.after(100,wait_ready)
            def finish():
                if app.latest.get('status')=='review' and not app.busy:
                    app.command('label','success');root.after(400,lambda:app.worker.send('close'))
                    root.after(450,shutdown)
                else:root.after(100,finish)
            def shutdown():
                if app.worker.done.is_set():root.destroy()
                else:root.after(100,shutdown)
            wait_ready()
        root.after(200,smoke)
        root.after(12000,lambda:(app.worker.send('close'),root.after(1000,root.destroy)))
    root.mainloop()


if __name__=='__main__':main()
