#!/usr/bin/env python3
"""Loopback-only read-only episode viewer. No camera/serial imports or dataset writes."""
from __future__ import annotations
import argparse
from collections import OrderedDict
import importlib.util
import json
import mimetypes
from pathlib import Path
import struct
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import parse_qs,urlparse
import zlib

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'apps/data_preview'
SUFFIXES={'.episode','.partial','.discarded'}


def ppm_to_png(raw):
    # Recorder's synthetic P6 format: header followed immediately by RGB bytes.
    parts=raw.split(b'\n',3)
    if len(parts)!=4 or parts[0]!=b'P6' or parts[2]!=b'255':raise ValueError('不支持的PPM格式')
    w,h=map(int,parts[1].split())
    if not 0<w<=4096 or not 0<h<=4096 or len(parts[3])!=w*h*3:raise ValueError('PPM尺寸/长度无效')
    def chunk(kind,data):
        return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
    pixels=b''.join(b'\0'+parts[3][row*w*3:(row+1)*w*3] for row in range(h))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(pixels))+chunk(b'IEND',b'')


class EpisodeStore:
    def __init__(self,root):
        self.root=Path(root).resolve();self.cache=OrderedDict();self.lock=threading.Lock()
        if not self.root.is_dir():raise ValueError('数据目录不存在')

    def path(self,name):
        if not name or Path(name).name!=name or Path(name).suffix not in SUFFIXES:
            raise ValueError('无效episode ID')
        path=(self.root/name).resolve()
        if not path.is_relative_to(self.root) or not path.is_dir():raise ValueError('episode路径越界或不存在')
        return path

    def catalog(self):
        items=[]
        for path in sorted(self.root.iterdir(),reverse=True):
            if path.suffix not in SUFFIXES or not path.is_dir():continue
            try:
                path=self.path(path.name)
                meta_path=path/'metadata.json'
                if not meta_path.resolve().is_relative_to(path):raise ValueError('metadata链接越界')
                meta=json.loads(meta_path.read_text())
                items.append({'id':path.name,'task':meta.get('task','未命名任务'),
                    'status':meta.get('status','unknown'),'source':meta.get('source','unknown'),
                    'success':meta.get('success'),'label':meta.get('label'),
                    'frames':meta.get('frame_count',0),'duration_s':meta.get('actual_duration_s'),
                    'teacher_demo_eligible':meta.get('teacher_demo_eligible',False),
                    'training_eligible':meta.get('training_eligible',False),
                    'diagnostic':meta.get('diagnostic',False)})
            except (OSError,ValueError,TypeError) as exc:
                items.append({'id':path.name,'task':'无法读取','status':'unreadable','error':str(exc)})
        return items

    def load(self,name):
        path=self.path(name);metadata=path/'metadata.json';frames=path/'frames.jsonl'
        if not metadata.resolve().is_relative_to(path) or not frames.resolve().is_relative_to(path):
            raise ValueError('数据文件链接越界')
        if not frames.exists():raise ValueError('episode没有frames.jsonl')
        if frames.stat().st_size>64*1024*1024:raise ValueError('单episode超过64MB，暂不支持载入')
        fingerprint=(metadata.stat().st_mtime_ns,frames.stat().st_mtime_ns,frames.stat().st_size)
        with self.lock:
            cached=self.cache.get(name)
            if cached and cached[0]==fingerprint:
                self.cache.move_to_end(name);return cached[1]
        meta=json.loads(metadata.read_text());rows=[];warnings=[]
        with frames.open() as stream:
            for line_no,line in enumerate(stream,1):
                if not line.strip():continue
                try:
                    row=json.loads(line)
                    if not isinstance(row,dict) or not isinstance(row.get('observation'),dict):raise ValueError('缺少observation')
                    rows.append(row)
                except (ValueError,TypeError) as exc:warnings.append(f'第{line_no}行损坏，已跳过：{exc}')
        result={'path':path,'metadata':meta,'rows':rows,'warnings':warnings}
        with self.lock:
            self.cache[name]=(fingerprint,result);self.cache.move_to_end(name)
            while len(self.cache)>8:self.cache.popitem(last=False)
        return result

    def detail(self,name):
        data=self.load(name);samples=[];base=None;ages=[];skews=[];previous=None;timeline_valid=True
        warnings=list(data['warnings'])
        for n,row in enumerate(data['rows']):
            timing=row.get('timing',{});obs=row['observation']
            role=obs.get('state_role',data['metadata'].get('state_role','student'))
            timestamp=timing.get('teacher_read_end_ns') if role=='teacher' else timing.get('student_read_end_ns')
            timestamp=timestamp or timing.get('prepared_ns') or timing.get('teacher_read_start_ns')
            if not isinstance(timestamp,(int,float)):
                timeline_valid=False;warnings.append(f'样本{n}缺少有效时间戳，无法正确回放');timestamp=previous if previous is not None else 0
            if base is None:base=timestamp
            if previous is not None and timestamp<=previous:
                timeline_valid=False;warnings.append(f'样本{n}时间戳未递增')
            previous=timestamp
            images={}
            for camera,image in obs.get('images',{}).items():
                age=image.get('age_at_prepare_ns');age=age/1e6 if isinstance(age,(int,float)) else None
                images[camera]={'camera_sequence':image.get('camera_sequence'),'age_ms':age,'reused':bool(image.get('reused'))}
                if age is not None:ages.append(age)
            skew=row.get('camera_arrival_skew_ns');skew=skew/1e6 if isinstance(skew,(int,float)) else None
            if skew is not None:skews.append(skew)
            samples.append({'index':n,'sequence':row.get('sequence',n),'time_s':(timestamp-base)/1e9,
                'state':obs.get('state'),'state_role':role,'teacher':row.get('teacher_position_raw'),
                'action':row.get('action'),'action_sent':bool(row.get('action_sent')),
                'images':images,'camera_skew_ms':skew,'health':row.get('teacher_health',{})})
        duration=samples[-1]['time_s'] if samples else 0
        if not samples:warnings.append('该记录没有可读样本')
        if len(samples)!=data['metadata'].get('frame_count'):warnings.append('实际可读样本数与metadata帧数不同')
        return {'id':name,'metadata':data['metadata'],'samples':samples,'warnings':warnings,'playback_safe':timeline_valid,
                'stats':{'frames':len(samples),'duration_s':duration,
                         'observed_hz':(len(samples)-1)/duration if duration>0 else None,
                         'max_frame_age_ms':max(ages) if ages else None,
                         'max_camera_skew_ms':max(skews) if skews else None}}

    def image(self,name,index,camera):
        data=self.load(name)
        if index<0 or index>=len(data['rows']):raise ValueError('帧索引越界')
        image=data['rows'][index]['observation'].get('images',{}).get(camera)
        if not isinstance(image,dict) or not isinstance(image.get('path'),str):raise ValueError('该路图像不存在')
        path=(data['path']/image['path']).resolve()
        if not path.is_relative_to(data['path']/'images'):raise ValueError('图像路径越界')
        if path.suffix.lower() not in ('.jpg','.jpeg','.png','.ppm'):raise ValueError('不支持的图像格式')
        if path.stat().st_size>20*1024*1024:raise ValueError('单张图像超过20MB')
        content=path.read_bytes()
        if path.suffix.lower()=='.ppm':return ppm_to_png(content),'image/png'
        return content,mimetypes.guess_type(path.name)[0] or 'application/octet-stream'

    def validate(self,name):
        self.load(name)  # enforce metadata/frames containment before calling the legacy validator
        spec=importlib.util.spec_from_file_location('offline_preview_validator',ROOT/'scripts/collection/validate_episode.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.validate(self.path(name))


class PreviewServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,store):self.store=store;super().__init__(address,Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,data,content_type='application/json',status=200):
        if content_type=='application/json':data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(data)

    def do_GET(self):
        hosts={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
        origin=self.headers.get('Origin')
        if self.headers.get('Host') not in hosts or (origin and origin not in {'http://'+host for host in hosts}):
            return self.reply({'error':'只允许本机同源访问'},status=403)
        url=urlparse(self.path);args=parse_qs(url.query)
        try:
            if url.path=='/api/episodes':return self.reply({'episodes':self.server.store.catalog(),'read_only':True})
            if url.path=='/api/episode':return self.reply(self.server.store.detail(args.get('id',[''])[0]))
            if url.path=='/api/image':
                content,kind=self.server.store.image(args.get('id',[''])[0],int(args.get('frame',['-1'])[0]),args.get('camera',[''])[0])
                return self.reply(content,kind)
            if url.path=='/api/validate':return self.reply(self.server.store.validate(args.get('id',[''])[0]))
            assets={'/':'index.html','/index.html':'index.html','/app.js':'app.js','/styles.css':'styles.css'}
            if url.path not in assets:return self.reply({'error':'不存在的路由'},status=404)
            path=ASSETS/assets[url.path]
            self.reply(path.read_bytes(),mimetypes.guess_type(path.name)[0]+'; charset=utf-8')
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:self.reply({'error':str(exc)},status=400)
    def do_POST(self):self.reply({'error':'只读页面，不支持写入'},status=405)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'data/demonstrations')
    p.add_argument('--port',type=int,default=8780)
    args=p.parse_args()
    server=PreviewServer(('127.0.0.1',args.port),EpisodeStore(args.data_root))
    print(f'数据预览：http://127.0.0.1:{server.server_port}/  （只读，Ctrl+C关闭）',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
