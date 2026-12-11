#!/usr/bin/env python3
"""Native Tk layout regression using synthetic images only; no devices or episode writes."""
import importlib.util
import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('layout_gui',Path(__file__).with_name('teacher_gui.py'))
gui=importlib.util.module_from_spec(spec);spec.loader.exec_module(gui)


class LayoutWorker:
    def __init__(self):
        self.events=queue.Queue();self.done=threading.Event()
    def send(self,*args): pass
    def snapshot(self):
        return {'status':'ready','connected':True,'mode':'simulate','frames':{},'history':[]}


def main():
    root=tk.Tk();cases=[]
    with patch.object(gui,'Worker',LayoutWorker):
        app=gui.App(root)
    try:
        # A full-size image reproduces the original Label geometry inflation.
        frame={'sequence':1,'arrival_ns':1,'extension':'ppm',
               'bytes':b'P6\n640 480\n255\n'+bytes((50,120,180))*(640*480)}
        frames=[frame]
        # Exercise JPEG (the real camera render path) when camera dependencies are installed.
        if importlib.util.find_spec('cv2') is not None:
            import cv2
            import numpy as np
            ok,jpeg=cv2.imencode('.jpg',np.full((720,1280,3),(50,120,180),dtype=np.uint8))
            assert ok
            frames.append(dict(frame,sequence=2,extension='jpg',bytes=jpeg.tobytes()))
        for width,height in ((960,640),(1280,800),(1500,850)):
            root.geometry(f'{width}x{height}+20+20')
            for paths,logs in ((False,False),(True,False),(False,True),(True,True)):
                app.paths_visible.set(paths);app.toggle_paths()
                app.log_visible.set(logs);app.toggle_log()
                root.update()
                for sample in frames:
                    for name in app.views:app.display_frame(name,sample)
                    root.update_idletasks()
                    for name,photo in app.photos.items():
                        canvas=app.views[name]
                        assert photo.width()<=canvas.winfo_width() and photo.height()<=canvas.winfo_height(),name
                rw,rh=root.winfo_width(),root.winfo_height()
                bounds=[]
                for button in (*app.action_buttons,app.check):
                    x=button.winfo_rootx()-root.winfo_rootx()
                    y=button.winfo_rooty()-root.winfo_rooty()
                    w,h=button.winfo_width(),button.winfo_height()
                    assert button.winfo_ismapped(),f'按钮未显示：{button}'
                    assert 0<=x and x+w<=rw and 0<=y and y+h<=rh, (button,x,y,w,h,rw,rh)
                    bounds.append([x,y,w,h])
                for name,photo in app.photos.items():
                    canvas=app.views[name]
                    assert photo.width()<=canvas.winfo_width() and photo.height()<=canvas.winfo_height(),name
                cases.append({'requested':[width,height],'actual':[rw,rh],
                              'paths_expanded':paths,'logs_visible':logs,'buttons_visible':len(bounds),'image_formats':[f['extension'] for f in frames]})
        print(json.dumps({'passed':True,'cases':cases,'hardware_accessed':False},ensure_ascii=False,indent=2))
    finally:root.destroy()


if __name__=='__main__':main()
