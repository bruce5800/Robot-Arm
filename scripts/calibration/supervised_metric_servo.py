#!/usr/bin/env python3
"""Measured board-relative execution, in an already enabled supervised session.

No FK, gravity lookup, PID writes or automatic unloading. A qualified empirical
Jacobian is verified on a fresh combination before descending in separate stages.
"""
import argparse
import json
import itertools
from pathlib import Path
import time
import cv2
import numpy as np
from calibrate_grasp_cameras import save_json
from guarded_position_bus import ensure
from local_visual_geometry import local_tool_measurement,board_pose,cube_measurement,charuco_pose_groups
from supervised_image_client import SessionClient
from real_cube_perception import detect_on_board
from tracked_board import track_groups
from image_grasp_geometry import ImageReference


def near_image(image, minimum_red_green):
    if not minimum_red_green:return image
    result=image.copy()
    result[cv2.subtract(image[:,:,2],image[:,:,1])<minimum_red_green]=0
    return result


class MetricReference:
    def __init__(self,gauge,*,maximum_position95_m=.002,near_reference=None):
        self.gauge=gauge;self.maximum_position95_m=maximum_position95_m;self.seed_gray=None;self.seed_points=None
        self.near=near_reference;self.sample_q=None;self.cube_ref=ImageReference(gauge) if near_reference else None

    def set_sample(self,sample):self.sample_q=np.array(sample['positions'])

    def cube_relative(self,image):
        ensure(self.near is not None and self.sample_q is not None,'缺少已验证近距参考')
        n=self.near;q=self.sample_q;anchor=np.array(n['anchor_q'])
        ensure(n['passed'] and n['max_cross_validation_error_m']<=.002,'近距图像模型未通过独立位置对比')
        ensure(n['jaw_range_raw'][0]<=q[5]<=n['jaw_range_raw'][1],'近距参考仅适用于同一张开状态')
        ensure(np.max(abs(q[:5]-anchor[:5]))<=48 and q[4]==anchor[4],'离开近距参考的局部关节范围')
        ensure(abs(sum(q[1:4])-sum(anchor[1:4]))<=32,'近距参考俯仰变化过大')
        found=self.cube_ref.observe(near_image(image,n.get('minimum_red_green',0)))
        delta=found['proxy_eef_m']-np.array(n['anchor_proxy_m'])
        ensure(np.linalg.norm(delta)<=n['maximum_delta_m'],'离开近距已验证图像区域')
        point=np.array(n['anchor_point_board_m'])+delta
        theta=(sum(q[1:4])-sum(self.gauge['contact_raw'][1:4]))*2*np.pi/4096
        axis=np.array([np.sin(theta),0.,-np.cos(theta)])
        return point,axis,{'perception':'anchored_cube_relative','axis_source':'encoder_reference_pitch',
            'relative_validation_max_error_m':n['max_cross_validation_error_m'],
            'anchor_conditional_precision':n['anchor_precision'],'local_delta_m':delta.tolist(),
            'metric_accuracy_verified':False,'cube_box':found['box'].tolist(),'cube_shape_error':found['shape_error']}
    def observe(self,image,*,max_noise95_px=5.):
        if self.near is not None:
            p,a,q=self.cube_relative(image)
            return np.r_[p*1000,0.,0.],dict(q,point_m=p.tolist(),axis=a.tolist(),
                feature_layout='position_mm_and_encoder_pitch',pitch_weight_mm_per_tick=.12)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        try:
            p,a,q=local_tool_measurement(image,self.gauge['intrinsics']['wrist'],self.gauge,
                max_position95_m=self.maximum_position95_m,max_axis95_deg=5.)
            self.seed_gray=gray.copy();self.seed_points=q.get('tracking_seed');q['perception']='fresh_board_ids'
        except ValueError as original:
            try:
                observations=charuco_pose_groups(image,self.gauge['intrinsics']['wrist'],combine=True,
                    max_position95_m=self.maximum_position95_m,max_axis95_deg=5.)
                p,a,q=local_tool_measurement(image,self.gauge['intrinsics']['wrist'],self.gauge,
                    max_position95_m=self.maximum_position95_m,max_axis95_deg=5.,observations_override=observations)
                self.seed_gray=gray.copy();self.seed_points=q.get('tracking_seed')
                q['perception']='combined_board_ids'
            except ValueError:
                if self.seed_gray is None or self.seed_points is None:raise original
                observations=track_groups(self.seed_gray,gray,self.seed_points['object_points'],self.seed_points['image_points'],self.gauge['intrinsics']['wrist'])
                p,a,q=local_tool_measurement(image,self.gauge['intrinsics']['wrist'],self.gauge,
                    max_position95_m=self.maximum_position95_m,max_axis95_deg=5.,observations_override=observations)
                q['perception']='direct_tracking_from_validated_ids'
        return np.r_[p*1000,0.,0.],dict(q,point_m=p.tolist(),axis=a.tolist(),
            feature_layout='position_mm_and_encoder_pitch',pitch_weight_mm_per_tick=.12)

    @staticmethod
    def augment(feature,q):
        result=feature.copy();result[3]=.12*sum(q[1:4]);return result


def read_object(client,gauge):
    values=[];seen=set();deadline=time.monotonic()+3.;errors=[]
    while time.monotonic()<deadline and len(values)<7:
        s=client.state();stamp=s['frame_times']['workspace']
        if stamp in seen:time.sleep(.04);continue
        seen.add(stamp)
        try:
            image=cv2.imread(s['frame_paths']['workspace']);pose=board_pose(image,gauge['intrinsics']['workspace'])
            center,quality=detect_on_board(image,pose,gauge['intrinsics']['workspace'])
            values.append((center,quality['rms_px']))
        except ValueError as exc:errors.append(str(exc))
        time.sleep(.05)
    ensure(len(values)>=5,'方块位置未获得稳定多帧观测：'+';'.join(errors[-2:]))
    points=np.array([v[0] for v in values]);ensure(np.max(np.ptp(points[:,:2],axis=0))<=.003,'方块位置多帧差异超过3mm')
    return np.median(points,axis=0),float(np.median([v[1] for v in values]))


def encode(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,list):return [encode(v) for v in value]
    return value


BOUNDED_STEPS=np.array(list(itertools.product(range(-2,3),repeat=4)),dtype=int)


def control_step(J,error):
    """Search all 625 bounded integer steps, including coupled corrections.

    A near-straight arm can require opposing joints to move together: every
    single-axis step worsens the error, while a coupled step improves it. This
    bounded search avoids both integer starvation and coordinate minima.
    """
    ensure(J.shape==(5,4) and error.shape==(5,) and np.isfinite(J).all() and np.isfinite(error).all(),'无效控制输入')
    residual=error[None,:]-BOUNDED_STEPS@J.T
    score=np.sum(residual**2,axis=1)
    # Among numerically equivalent improvements prefer smaller motion.
    score+=1e-10*np.sum(BOUNDED_STEPS**2,axis=1)
    step=BOUNDED_STEPS[int(np.argmin(score))].copy()
    ensure(np.any(step) and np.linalg.norm(error-J@step)<np.linalg.norm(error),'没有能降低误差的受限步长')
    return step


def target_reached(error,height_mm):
    # Intermediate waypoints need not be approached more precisely than the
    # validated camera noise. The final contact target remains tighter than
    # the 2mm conditional position gate and the open-jaw capture margin.
    position_tolerance=1.5 if height_mm==10 else 2.
    pitch_ticks=32
    return bool(np.linalg.norm(error[:2])<=position_tolerance and abs(error[2])<=position_tolerance and abs(error[3])<=.12*pitch_ticks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True);p.add_argument('--gauge',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validate-only',action='store_true');p.add_argument('--height-mm',type=int,choices=(55,45,40,35,25,18,14,10,60))
    p.add_argument('--validation-report',type=Path)
    p.add_argument('--target-object-report',type=Path,help='下降期间复用本轮已验证悬空取景的静止方块位置')
    p.add_argument('--tracking-seed',type=Path,help='上一已验证姿态的腕部图像；跟踪仍须通过相同几何和精度检查')
    p.add_argument('--near-reference',type=Path,help='经独立位置对比的最后10mm方块相对图像模型')
    a=p.parse_args()
    ensure(not a.output.exists(),'保留既有闭环记录');ensure(a.validate_only or a.height_mm is not None,'需要选择验证或目标高度')
    a.output.mkdir(parents=True);gauge=json.loads(a.gauge.read_text());fit=json.loads(a.fit.read_text())
    ensure(fit['quality']['passed'] is True,'实测雅可比未通过');J=np.asarray(fit['jacobian'])*1000
    ensure(fit.get('feature_layout')=='position_mm_and_encoder_pitch','需要重新测量编码器姿态约束的局部响应')
    near=json.loads(a.near_reference.read_text()) if a.near_reference else None
    c=SessionClient(a.session);ref=MetricReference(gauge,maximum_position95_m=.005 if a.validate_only or a.height_mm>=35 else .002,near_reference=near)
    if a.tracking_seed:ref.observe(cv2.imread(str(a.tracking_seed)))
    report={'kind':'supervised_metric_visual_servo','physical_grasp_success':False,'passed':False,'records':[]}
    origin=None
    try:
        initial=c.measure(ref);origin=initial['state']['goals'].copy()
        if a.validate_only:
            target=origin.copy()
            for i,d in [(0,10),(1,-10),(2,-10),(3,20)]:target[i]+=d
            c.ramp(target);value=c.measure(ref)
            predicted=J@(value['q'][:4]-initial['q'][:4]);actual=value['feature']-initial['feature']
            error=float(np.linalg.norm(predicted-actual))
            report.update(prediction_error_mm_equivalent=error,initial=encode(initial),validation=encode(value),passed=error<=3.)
            c.ramp(origin);c.measure(ref)
        else:
            ensure(a.validation_report is not None,'下降前需要独立组合验证')
            verification=json.loads(a.validation_report.read_text());ensure(verification['passed'] is True,'独立组合验证未通过')
            if a.target_object_report:
                saved=json.loads(a.target_object_report.read_text())
                ensure(saved['passed'] is True and saved['kind']=='supervised_metric_visual_servo','方块位置来源未验证')
                obj=np.array(saved['object_board_m']);rms=saved['object_rms_px']
            else:obj,rms=read_object(c,gauge)
            target=np.r_[(obj+[0.,.003,0.])[:2]*1000,float(a.height_mm),.12*sum(gauge['contact_raw'][1:4]),0.]
            report.update(target=target.tolist(),object_board_m=obj.tolist(),object_rms_px=rms)
            best=float('inf');stale=0
            for index in range(200):
                if near:time.sleep(.23)
                value=c.measure(ref,count=5 if near else 3,timeout=3.)
                f=value['feature'];q=value['q'];error=target-f
                ensure(8.<=f[2]<=100.,'夹持点离开8–100mm测试高度范围')
                axis=np.asarray(value['quality']['axis'])
                ensure(np.linalg.norm(axis[:2])<np.sin(np.deg2rad(20)),'夹持方向偏离垂直超过20度')
                record={'index':index,'measurement':encode(value),'target':target.tolist(),'error_mm_equivalent':error.tolist()}
                report['records'].append(record);save_json(a.output/'report.json',report)
                if target_reached(error,a.height_mm):
                    ensure(np.linalg.norm(axis[:2])<=np.sin(np.deg2rad(5)),'编码器基准与视觉夹持方向差异超过5度')
                    report['passed']=True;break
                distance=float(np.linalg.norm(error))
                if distance<best-.2:best=distance;stale=0
                else:stale+=1
                ensure(stale<20,'20次观测未见有效误差下降，保持当前位置')
                ensure(np.max(abs(q[:4]-np.asarray(fit['q'][0])))<160,'离开已测局部模型范围，需要重测响应')
                step=control_step(J,error)
                goal=np.array(value['state']['goals']);goal[:4]+=step;c.move(goal)
            else:raise ValueError('达到200步控制预算')
            report['final']=encode(c.measure(ref))
    except Exception as exc:
        report.update(error=str(exc),passed=False)
        if a.validate_only and origin is not None:
            try:c.ramp(origin)
            except Exception as back:report['return_error']=str(back)
    finally:save_json(a.output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','initial','validation','final']},ensure_ascii=False),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
