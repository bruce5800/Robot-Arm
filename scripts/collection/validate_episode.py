#!/usr/bin/env python3
"""Offline format/timing validation. Does not validate grasp success or physical safety."""
import argparse
import json
import math
from pathlib import Path


def validate(path):
    path=Path(path).resolve()
    meta=json.loads((path/'metadata.json').read_text())
    errors=[]
    times=[]
    reused=0
    count=0
    schema=meta.get('schema_version')
    teacher_only=schema==2 and meta.get('record_kind')=='teacher_readonly'
    if schema not in (1,2) or (schema==2 and not teacher_only): errors.append('未知schema版本/记录类型')
    if meta.get('status')!='complete': errors.append('episode不是complete（partial/discarded不用于训练）')
    if meta.get('source') in ('hardware','hardware_teacher_only'):
        for name in ('robot_config.json','motor_snapshot.json'):
            if not (path/name).is_file(): errors.append('缺少硬件快照：'+name)
    with (path/'frames.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            n=count;count+=1
            if row['sequence']!=n: errors.append(f'{n}:序号不连续')
            state=row['observation']['state']
            action=row['action']
            if len(state)!=6 or any(type(v)!=int or not 0<=v<=4095 for v in state):
                errors.append(f'{n}:状态维度/原始刻度无效')
            if row['action_sent']:
                if not isinstance(action,list) or len(action)!=6 or any(type(v)!=int or not 0<=v<=4095 for v in action):
                    errors.append(f'{n}:动作无效')
            elif action is not None: errors.append(f'{n}:只读数据不应含已发送动作')
            timing=row['timing']
            a,b=[timing[k] for k in ('teacher_read_start_ns','teacher_read_end_ns')]
            if teacher_only:
                if not a<=b<=timing['prepared_ns']: errors.append(f'{n}:教师观测时间顺序异常')
                if row['action_sent'] or action is not None or row.get('student_state') is not None:
                    errors.append(f'{n}:教师只读记录包含学生动作/状态')
                if row['observation'].get('state_role')!='teacher' or row['teacher_position_raw']!=state:
                    errors.append(f'{n}:教师状态语义不一致')
                if timing.get('action_send_start_ns') is not None or timing.get('action_send_end_ns') is not None:
                    errors.append(f'{n}:只读模式不应有动作发送时刻')
            else:
                c,d=[timing[k] for k in ('student_read_start_ns','student_read_end_ns')]
                if not a<=b<=c<=d<=timing['prepared_ns']: errors.append(f'{n}:观测时间顺序异常')
            if times and a<=times[-1]: errors.append(f'{n}:采样时间未严格递增')
            times.append(a)
            if row['action_sent']:
                if not timing['prepared_ns']<=timing['action_send_start_ns']<=timing['action_send_end_ns']:
                    errors.append(f'{n}:动作与观测时间顺序异常')
            images=row['observation']['images']
            if teacher_only:
                if set(images)!=set(('workspace','wrist')): errors.append(f'{n}:双相机缺失一路')
                arrivals=[image['arrival_ns'] for image in images.values()]
                skew=max(arrivals)-min(arrivals) if arrivals else 0
                if skew>meta['max_camera_skew_ms']*1e6 or skew!=row.get('camera_arrival_skew_ns'):
                    errors.append(f'{n}:两路相机到达时间差超限/不一致')
            for name,image in images.items():
                age=timing['prepared_ns']-image['arrival_ns']
                if not 0<=age<=meta['max_camera_age_ms']*1e6: errors.append(f'{n}:图像过期')
                if age!=image['age_at_prepare_ns']: errors.append(f'{n}:图像年龄不一致')
                target=(path/image['path']).resolve()
                if not target.is_relative_to(path):
                    errors.append(f'{n}:图像路径逃逸episode')
                    continue
                if not target.is_file(): errors.append(f'{n}:图像缺失')
                else:
                    with target.open('rb') as f: header=f.read(3)
                    if header not in (b'P6\n',b'\xff\xd8\xff'): errors.append(f'{n}:图像签名异常')
                reused+=int(image['reused'])
    if count!=meta['frame_count'] or count==0: errors.append('帧数不一致/空episode')
    eligible=bool(meta.get('source')=='hardware' and meta.get('motion_enabled') and
                  meta.get('success') and meta.get('status')=='complete' and count)
    if meta['training_eligible']!=eligible: errors.append('训练资格标记不一致')
    if teacher_only:
        demo_ok=bool(meta.get('source')=='hardware_teacher_only' and meta.get('success') and
                     meta.get('status')=='complete' and count and not meta.get('diagnostic'))
        if meta.get('teacher_demo_eligible')!=demo_ok: errors.append('教师演示资格标记不一致')
    rate=(len(times)-1)*1e9/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None
    return {'path':str(path),'frames':count,'observed_sample_hz':rate,'reused_image_frames':reused,
            'source':meta['source'],'teacher_demo_eligible':meta.get('teacher_demo_eligible',False),'training_eligible':meta['training_eligible'],
            'errors':errors,'note':'仅格式/时序检查；不验证图像完整解码、抓取成功、曝光时刻或硬件安全'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path)
    args=p.parse_args()
    try:
        result=validate(args.episode)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        raise SystemExit(bool(result['errors']))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(1,f'校验失败：{exc}\n')
