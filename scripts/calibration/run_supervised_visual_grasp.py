#!/usr/bin/env python3
"""One supervised real visual grasp, using qualified empirical execution.

This validates the physical execution layer. It does not claim an ACT policy
deployment: phase order and guards here are explicit. No enabling or PID writes;
the separate supervised session must already hold an operator-confirmed pose.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import cv2
import numpy as np
from calibrate_grasp_cameras import save_json
from guarded_position_bus import ensure
from supervised_image_client import SessionClient
from supervised_metric_servo import MetricReference,encode,target_reached,near_image,read_object
from local_servo_runtime import erase_empty_probe_cycles
from image_grasp_geometry import visible_cube_box,ImageReference
from real_cube_perception import attachment_consistent,visible_in_volume
from local_visual_geometry import board_pose
from audit_local_gauge import external_marker_pixels,fixed_reference_check
from park_approach import acquire_from_park
from verify_visual_hold import verify


def fresh_near_reference(gauge,stages,minimum_red_green=0):
    """Validate relative RGB changes against the same descent's board poses."""
    ref=ImageReference(gauge)
    observations=[]
    for height in (25,18,14):
        stage=stages[height]
        ensure(stage['passed'] and stage['target'][2]==height,'缺少本次已通过的近距高度')
        value=stage['final'];quality=value['quality'];q=value['q']
        precision=quality['conditional_precision']
        ensure(precision['passed'] and precision['position95_m']<=.002 and
               precision['axis95_deg']<=5,'近距基准的板面位姿不可靠')
        ensure(abs(q[5]-gauge['open_q6'])<=8,'建立近距基准时夹爪开度有误')
        path=value['state']['frame_paths']['wrist']
        proxy=ref.observe(near_image(cv2.imread(path),minimum_red_green))['proxy_eef_m']
        observations.append((np.asarray(value['feature'][:3])*.001,proxy,q))
    p0,v0,q0=observations[0]
    errors=[float(np.linalg.norm((p-p0)-(v-v0))) for p,v,_ in observations[1:]]
    ensure(max(errors)<=.002,'近距红块相对位移与棋盘测量差异超过2mm')
    ensure(all(q[4]==q0[4] and abs(q[5]-q0[5])<=4 for _,_,q in observations),'近距验证期间腕旋转或开度变化')
    p,v,q=observations[-1]
    return {'kind':'validated_local_cube_relative_reference','passed':True,
            'cross_validation_errors_m':errors,'max_cross_validation_error_m':max(errors),
            'anchor_point_board_m':p.tolist(),'anchor_proxy_m':v.tolist(),'anchor_q':q,
            'anchor_image':path,'anchor_precision':precision,'jaw_range_raw':[q[5]-5,q[5]+5],
            'maximum_delta_m':.010,'minimum_red_green':minimum_red_green,'physical_grasp_success':False}


def check_final_contact(stage):
    value=stage['final']
    error=np.asarray(stage['target'])-np.asarray(value['feature'])
    ensure(stage['passed'] and stage['target'][2]==10 and target_reached(error,10),
           '闭合前最终多帧测量未通过接触位姿检查')
    ensure(np.linalg.norm(value['quality']['axis'][:2])<=np.sin(np.deg2rad(5)),
           '闭合前夹持方向偏差超过5度')


def loaded_edge(c,point,contact):
    """Subdivide one verified edge. Never advance on sagging supply or lag."""
    goal=np.array(c.state()['goals'])
    target=np.array([*point,contact['goal_q6']])
    ensure(target.shape==(6,) and np.all(np.abs(target-goal)<=[2,2,2,4,0,0]),
           '带载路径不连续或腕旋转、夹持目标变化')
    while np.any(goal!=target):
        step=goal+np.sign(target-goal)
        deadline=time.monotonic()+1.
        while True:
            state=c.state()
            sample=state['sample']
            ensure(np.array_equal(state['goals'],goal),'带载目标已改变')
            ensure(abs(sample['positions'][5]-contact['actual_q6'])<=8,'带载时夹爪反馈改变')
            v=min(sample['voltage'])
            ensure(v>=6.5,'带载电压低于保护门槛')
            if v>6.5 and abs(sample['positions'][1]-step[1])<=16:
                break
            ensure(time.monotonic()<deadline,'带载供电余量或肩部跟随未恢复，停止追加目标')
            time.sleep(.08)
        c.move(step.tolist())
        time.sleep(.14)
        goal=step


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True);p.add_argument('--gauge',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--execute-empty-and-grasp',action='store_true')
    p.add_argument('--resume-approach-from',type=Path,help='同一通电会话中继续已经完成14mm阶段的接近')
    p.add_argument('--finish-contact',action='store_true',help='仅同一会话、同一已对准姿态，在首次闭合无阻力后再试最多20刻度')
    p.add_argument('--near-reference',type=Path)
    p.add_argument('--from-park',action='store_true',help='从已支撑、已使能的板边停放位置自主起升、定位、抓取和验收')
    p.add_argument('--recheck-park-hover',type=Path,help='同一会话中空爪起升成功但首次响应拟合失败，重新测量')
    a=p.parse_args();ensure(a.execute_empty_and_grasp,'需要显式执行入口');ensure(not a.output.exists(),'保留已有实机报告')
    ensure(not a.finish_contact or a.resume_approach_from is not None,'补夹必须有同一次接近记录')
    ensure(not a.from_park or not (a.resume_approach_from or a.near_reference),'自动起升禁止恢复旧轨迹或旧目标')
    ensure(not a.recheck_park_hover or a.from_park,'仅限板边起升后的测量')
    a.output.mkdir(parents=True);g=json.loads(a.gauge.read_text());c=SessionClient(a.session);ref=MetricReference(g,maximum_position95_m=.005)
    report={'kind':'real_supervised_visual_grasp','uses_learned_policy':False,'physical_grasp_success':False,
            'torque_off_confirmed':False,'stages':[]};fit=None;validation=None;object_report=None;counter=0
    def run(script,arguments,folder):
        cmd=[sys.executable,str(Path(__file__).with_name(script)),*arguments,'--output',str(folder)]
        result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'command_output.txt').write_text(result.stdout)
        print(result.stdout[-1800:],flush=True)
        ensure((folder/'report.json').exists(),'子步骤未输出报告')
        return json.loads((folder/'report.json').read_text())
    def calibrate(label):
        nonlocal fit,validation,counter
        counter+=1;folder=a.output/f'calibration_{counter:02d}_{label}'
        result=run('measure_planar_image_response.py',['--session',str(a.session),'--gauge',str(a.gauge),'--metric','--amplitude','24'],folder)
        ensure(result['passed'],'局部响应或独立组合验证失败：'+str(result.get('error')))
        fit=folder/'metric_fit.json';validation=folder/'report.json'
    def servo(height,label):
        nonlocal object_report,counter
        for attempt in range(2):
            counter+=1;folder=a.output/f'servo_{counter:02d}_{label}_{attempt}'
            args=['--session',str(a.session),'--gauge',str(a.gauge),'--fit',str(fit),
                  '--validation-report',str(validation),'--height-mm',str(height)]
            if object_report:args+=['--target-object-report',str(object_report)]
            if a.near_reference and height==10:args+=['--near-reference',str(a.near_reference)]
            result=run('supervised_metric_servo.py',args,folder);report['stages'].append({'path':str(folder),'passed':result['passed']})
            save_json(a.output/'report.json',report)
            if result['passed']:
                if object_report is None:object_report=folder/'report.json'
                return result
            ensure(height>=35,'下降阶段未通过：'+str(result.get('error')))
            state=c.measure(ref)
            ensure(state['feature'][2]>=35 and attempt==0,'下降阶段未通过：'+str(result.get('error')))
            calibrate(f'retry_{label}')
        raise ValueError('重测后仍未达到目标')
    def images(label):
        state=c.state();folder=a.output/label;folder.mkdir()
        for name,path in state['frame_paths'].items():
            (folder/f'{name}.jpg').write_bytes(Path(path).read_bytes())
        save_json(folder/'state.json',state)
        return state
    try:
        report['started_from_park']=a.from_park
        if a.recheck_park_hover:
            source=a.recheck_park_hover
            prior=json.loads((source/'report.json').read_text())
            acquisition=json.loads((source/'acquisition.json').read_text())
            calibration=json.loads((source/'calibration_01_hover/report.json').read_text())
            s=c.state()
            ensure(acquisition['passed'] and prior['started_from_park'] and not prior['stages'] and
                   calibration.get('returned_to_probe_start') and not calibration['passed'] and
                   calibration.get('error')=='图像响应拟合或可观测性未通过','不符合空爪复测条件')
            last=prior['last_state']
            ensure(Path(last['frame_paths']['wrist']).resolve().parent==(a.session/'frames').resolve() and
                   s['home']==last['home'] and s['goals']==last['goals']==calibration['baseline_goals'] and
                   s['last_command']==last['last_command'] and 0<=s['heartbeat_ns']-last['heartbeat_ns']<180_000_000_000 and
                   max(abs(np.subtract(s['sample']['positions'],last['sample']['positions'])))<=3,'复测姿态或会话变化')
            cube=read_object(c,g)[0]
            ensure(np.linalg.norm(cube-acquisition['object_board_m'])<=.003,'红块位置改变')
            ensure(fixed_reference_check(cv2.imread(s['frame_paths']['workspace']),{},None,
                   external_marker_pixels(cv2.imread(str(source/'park/workspace.jpg'))))['passed'],'板面移动')
            ensure(45<=c.measure(ref)['feature'][2]<=75,'复测高度不符')
            report.update(acquisition_from=str(source),park_cube_m=cube.tolist())
        elif a.from_park:
            images('park')
            cube=acquire_from_park(c,g,ref,a.output)
            report['park_cube_m']=cube.tolist()
        if a.resume_approach_from:
            source=a.resume_approach_from;previous=json.loads((source/'report.json').read_text());state=c.state()
            ensure(state['home']==previous['last_state']['home'] and state['goals']==previous['last_state']['goals'],'恢复源并非当前会话最后目标')
            if a.finish_contact:
                ensure(previous.get('error')=='夹爪未检测到稳定接触，禁止空夹抬升' and
                       state['goals'][5]==g['contact_q6']-12,'不符合首次无阻力停点')
                prior=previous['last_state']
                ensure(prior['last_command']==state['last_command'] and
                       Path(prior['frame_paths']['wrist']).resolve().parent==(a.session/'frames').resolve() and
                       0<=state['heartbeat_ns']-prior['heartbeat_ns']<180_000_000_000,'补夹会话或时序不匹配')
                final=json.loads((Path(previous['stages'][-1]['path'])/'report.json').read_text())
                ensure(final['final']['state']['goals'][:5]==state['goals'][:5] and
                       np.max(abs(np.array(state['sample']['positions'][:5])-final['final']['q'][:5]))<=3,'补夹前臂身发生变化')
                wi=cv2.imread(state['frame_paths']['wrist'])
                before=cv2.imread(str(source/'before_close/wrist.jpg'))
                closed=cv2.imread(prior['frame_paths']['wrist'])
                ensure(attachment_consistent(*visible_cube_box(closed),*visible_cube_box(wi)),'停点之后红块发生移动')
                # The inner jaw faces pick up dark red reflections as they close.
                for frame in (before,wi):
                    frame[cv2.subtract(frame[:,:,2],frame[:,:,1])<40]=0
                ensure(attachment_consistent(*visible_cube_box(before),*visible_cube_box(wi)),'补夹前红块相对位置不一致')
                ensure(fixed_reference_check(cv2.imread(state['frame_paths']['workspace']),{},None,
                      external_marker_pixels(cv2.imread(str(source/'before_close/workspace.jpg'))))['passed'],'板面参考改变')
                report['contact_resumed_from']=str(source)
            else:ensure(state['sample']['positions'][5]>=g['open_q6']-10,'恢复接近前夹爪必须张开')
            ancestors=set()
            while previous.get('resumed_from'):
                ensure(str(source) not in ancestors,'恢复源形成循环');ancestors.add(str(source))
                source=Path(previous['resumed_from']);previous=json.loads((source/'report.json').read_text())
            completed={int(d['target'][2]):p for p in source.glob('servo*/report.json') if (d:=json.loads(p.read_text())).get('passed')}
            ensure(all(h in completed for h in (55,45,40,35,25,18,14)),'恢复源未完成规定的接近阶段')
            candidates=[p for p in sorted(source.glob('calibration*/metric_fit.json')) if json.loads(p.read_text())['quality']['passed']]
            ensure(candidates and a.near_reference is not None,'缺少已验证的接近模型')
            fit=candidates[-1];validation=fit.parent/'report.json';object_report=completed[55]
            hover=json.loads(object_report.read_text())['final']['state'];lift_origin=hover['goals']
            descent_seq=int(Path(hover['last_command']['name']).stem)
            report['resumed_from']=str(source);images('before_resume')
            if not a.finish_contact:final=servo(10,'approach10_resumed')
        else:
            initial=c.measure(ref);ensure(initial['feature'][2]>=35,'开始时需已验证悬空，夹持基准点高于35mm')
            ensure(initial['state']['sample']['positions'][5]>=g['open_q6']-10,'开始时夹爪未充分张开')
            images('before');calibrate('hover');hover_result=servo(55,'hover55')
            if a.from_park:
                ensure(np.linalg.norm(cube-hover_result['object_board_m'])<=.003,'悬空复核发现红块变化')
            lift_origin=c.state()['goals'].copy();descent_seq=max(int(p.stem) for p in (a.session/'commands').glob('*.json'))
            servo(45,'approach45');servo(40,'approach40');calibrate('above_object')
            stages={height:servo(height,f'approach{height}') for height in (35,25,18,14)}
            near=fresh_near_reference(g,stages,60 if a.from_park else 0)
            a.near_reference=a.output/'near_reference.json'
            save_json(a.near_reference,near)
            final=servo(10,'approach10')
        check_final_contact(final)
        c=SessionClient(a.session)
        report['contact_approach']=final['final'];before_close=images('before_close')
        # Close slowly. A repeated static goal error, not a transient tracking
        # lag, establishes a blocked-jaw candidate; visual lift proves grasp.
        minimum=g['contact_q6']-(32 if a.finish_contact or a.from_park else 12);contact=None
        extension=False
        for _ in range(100):
            state=c.state();goal=np.array(state['goals']);actual=state['sample']['positions'][5]
            if actual-goal[5]>=12 or goal[5]<=minimum:
                checks=[]
                for _ in range(6):
                    time.sleep(.08);s=c.state();checks.append(s['sample']['positions'][5])
                if max(checks)-min(checks)<=3 and min(checks)-goal[5]>=8 and min(checks)>g['empty_closed_q6']+40:
                    contact={'actual_q6':float(np.median(checks)),'goal_q6':int(goal[5]),'static_error_ticks':float(np.median(checks)-goal[5])};break
                ensure(goal[5]>minimum,'夹爪未检测到稳定接触，禁止空夹抬升')
            if a.from_park and goal[5]<=g['contact_q6']-12 and not extension:
                ensure(np.max(abs(np.array(state['sample']['positions'][:5])-final['final']['q'][:5]))<=3,'闭合时臂身变化')
                def filtered(s):
                    image=cv2.imread(s['frame_paths']['wrist'])
                    image[cv2.subtract(image[:,:,2],image[:,:,1])<40]=0
                    return visible_cube_box(image)
                ensure(attachment_consistent(*filtered(before_close),*filtered(state)),'闭合时红块相对位置变化')
                ensure(fixed_reference_check(cv2.imread(state['frame_paths']['workspace']),{},None,
                    external_marker_pixels(cv2.imread(before_close['frame_paths']['workspace'])))['passed'],'闭合时板面变化')
                extension=True
            goal[5]=max(int(goal[5])-(1 if a.finish_contact or extension else 2),minimum);c.move(goal);time.sleep(.06)
        ensure(contact is not None,'夹爪接触检查未通过');report['jaw_contact_candidate']=contact
        contact_state=images('closed_on_board')
        wrist_box,wrist_area=visible_cube_box(cv2.imread(contact_state['frame_paths']['wrist']))
        object_center=np.array(json.loads(object_report.read_text())['object_board_m'])
        external_contact=cv2.imread(contact_state['frame_paths']['workspace'])
        external_pose=board_pose(external_contact,g['intrinsics']['workspace'])
        ext_box,ext_area=visible_in_volume(external_contact,external_pose,g['intrinsics']['workspace'],target_xy=object_center[:2],maximum_height=.10)
        board_reference=external_marker_pixels(external_contact)
        ensure(len(board_reference)>=4,'抬升验证缺少固定板面参考')
        # Retrace actual EMPTY approach command edges with the jaw held closed.
        path=[lift_origin[:5]]
        for file in sorted((a.session/'commands').glob('*.json')):
            if int(file.stem)<=descent_seq:continue
            command=json.loads(file.read_text())
            if command['action']=='move':path.append(command['goal'][:5])
        path=erase_empty_probe_cycles(path);hold_q6=contact['goal_q6']
        ensure(path[-1]==c.state()['goals'][:5],'抬升路径末端不一致')
        save_json(a.output/'verified_approach_path.json',path)
        for point in reversed(path[:-1]):
            if a.from_park:
                loaded_edge(c,point,contact)
                continue
            state=c.state();ensure(state['sample']['positions'][5]>=contact['actual_q6']-8,'抬升中夹爪反馈提示可能脱落')
            c.move([*point,hold_q6]);time.sleep(.05)
        lifted=c.measure(ref);report['lifted_tool']=encode(lifted)
        contact_height=final['final']['feature'][2]
        if a.from_park:
            report['height_corrections']=[]
            for _ in range(4):
                z=lifted['feature'][2]
                if z>=max(51,contact_height+38):break
                s=c.state()
                ensure(z>=48 and abs(s['sample']['positions'][1]-s['goals'][1])<=19,'抬升不足，禁止盲目追加目标')
                ensure(abs(s['sample']['positions'][5]-contact['actual_q6'])<=3,'夹持反馈改变')
                ensure(attachment_consistent(wrist_box,wrist_area,*visible_cube_box(cv2.imread(s['frame_paths']['wrist']))),'抬升时红块滑移')
                external=cv2.imread(s['frame_paths']['workspace'])
                ensure(fixed_reference_check(external,{},None,board_reference)['passed'],'板面移动')
                box,_=visible_in_volume(external,external_pose,g['intrinsics']['workspace'],target_xy=object_center[:2],maximum_height=.10)
                ensure(np.mean(ext_box[2:]-box[2:])>=12,'手外未见足够抬升')
                goal=s['goals'].copy();goal[1]-=2
                loaded_edge(c,goal[:5],contact);time.sleep(.25)
                lifted=c.measure(ref,count=5)
                report['height_corrections'].append(encode(lifted))
            save_json(a.output/'report.json',report)
            proof=verify(a.session,a.output,g)
            save_json(a.output/'hold_verification.json',proof)
            images('final_hold')
            ensure(proof['physical_grasp_success'],'未通过连续双视角保持验收')
            report['physical_grasp_success']=True
            print('自动起升、抓取、抬升与保持验收通过，等待有人值守的处置',flush=True)
            return 0
        ensure(lifted['feature'][2]-contact_height>=37,'扣除粗/细定位不确定性后，抬升量不足30mm')
        ensure(lifted['feature'][2]>=50,'扣除粗定位不确定性后，保持高度不足45mm')
        # Require simultaneous wrist attachment and external displacement for
        # >=1s. A table cube shrinks in the wrist view when the empty hand lifts.
        records=[];started=None;deadline=time.monotonic()+5;last_stamp=None
        while time.monotonic()<deadline:
            s=c.state();stamp=s['frame_times']['wrist']
            if stamp==last_stamp:time.sleep(.04);continue
            last_stamp=stamp;wi=cv2.imread(s['frame_paths']['wrist']);ex=cv2.imread(s['frame_paths']['workspace'])
            try:
                wb,wa=visible_cube_box(wi)
                eb,ea=visible_in_volume(ex,external_pose,g['intrinsics']['workspace'],target_xy=object_center[:2],maximum_height=.10)
                tool_feature,tool_quality=ref.observe(wi)
                fixed=fixed_reference_check(ex,{},None,board_reference)
                shift=float(np.linalg.norm((eb[[1,3]]+eb[[0,2]]-ext_box[[1,3]]-ext_box[[0,2]])/2))
                passed=attachment_consistent(wrist_box,wrist_area,wb,wa) and shift>=12 and fixed['passed'] and s['sample']['positions'][5]>=contact['actual_q6']-8 and tool_feature[2]>=max(50,contact_height+37)
                record={'stamp':stamp,'passed':bool(passed),'external_shift_px':shift,'external_center_px':((eb[[1,3]]+eb[[0,2]])/2).tolist(),
                        'tool_height_mm':float(tool_feature[2]),'wrist_box':wb.tolist(),'wrist_area':wa,'fixed_board':fixed,'frames':s['frame_paths']}
            except ValueError as exc:passed=False;record={'stamp':stamp,'passed':False,'error':str(exc)}
            records.append(record)
            if passed:
                if started is None:started=stamp
                if stamp-started>=1_000_000_000:
                    streak=[v for v in records if v['stamp']>=started and v['passed']]
                    centers=np.array([v['external_center_px'] for v in streak])
                    if len(streak)>=8 and np.max(np.ptp(centers,axis=0))<=3:
                        report['physical_grasp_success']=True;break
            else:started=None
            time.sleep(.08)
        report['hold_verification']=records;images('final_hold')
        ensure(report['physical_grasp_success'],'持续双相机抬升验证未通过，不能认定抓取成功')
    except Exception as exc:report['error']=str(exc)
    finally:
        try:report['last_state']=c.state()
        except Exception as exc:report['session_error']=str(exc)
        report['power_state']='原目标保持；关闭扭矩前必须恢复实体支撑'
        save_json(a.output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['last_state','contact_approach','lifted_tool','hold_verification']},ensure_ascii=False),flush=True)
    return 0 if report['physical_grasp_success'] else 2


if __name__=='__main__':raise SystemExit(main())
