"""Empty-hand acquisition from the supported side of the instrumented board.

The supported start is deliberately local: this is not a global IK solution.
Never move the base until the wrist sees verified free-space clearance.
"""
import time

import cv2
import numpy as np

from audit_local_gauge import external_marker_pixels, fixed_reference_check
from calibrate_grasp_cameras import save_json
from guarded_position_bus import ensure
from supervised_metric_servo import MetricReference, encode, read_object
from image_grasp_geometry import visible_cube_box


class ParkReference:
    """Red can separate the bordering cube from black ink. Track per channel."""
    def __init__(self,ref,gauge):
        self.ref=ref
        self.red=MetricReference(gauge,maximum_position95_m=ref.maximum_position95_m)

    def observe(self,image,*,max_noise95_px):
        try:
            return self.ref.observe(image,max_noise95_px=max_noise95_px)
        except ValueError:
            f,q=self.red.observe(cv2.cvtColor(image[:,:,2],cv2.COLOR_GRAY2BGR),
                                 max_noise95_px=max_noise95_px)
            return f,dict(q,channel='red')


def check_start(q, feature, axis, cube_mm, gauge):
    # This envelope covers the measured upright parking posture, not the
    # folded, sideways pose. These limits do not set a destination.
    q = np.asarray(q)
    ensure(q.shape == (6,) and np.isfinite(q).all(), '无效的停放姿态')
    original=np.all(np.abs(q[:4]-[1979,2704,2478,2689]) <= [25,40,35,35])
    side=np.all(np.abs(q[:4]-[1946,2658,2541,2667]) <= [10,12,12,12])
    ensure(original or side,
           '起点超出板边直立停放区，禁止自动启动')
    opened=abs(q[5]-gauge['open_q6']) <= 8
    ensure(q[4] == gauge['contact_raw'][4] and (opened or (side and abs(q[5]-2185)<=5)),
           '停放区要求腕旋转与标定一致、夹爪为空且张开')
    ensure(-9 <= feature[2] <= 15 and np.linalg.norm(axis[:2]) < .23 and axis[2]<0,
           '起点不是受支撑的朝下姿态')
    ensure(35 <= cube_mm[1]-feature[1] <= 70 and abs(cube_mm[0]-feature[0])<=24,
           '红块与停放指垫间距不足或超出已测局部区域')


def yaw_step(feature, cube_mm):
    ensure(45 <= feature[2] <= 85, '未验证空爪净空，禁止底座横移')
    error = cube_mm[1]+3-feature[1]
    if abs(error) <= 5:
        return 0
    # The measured base response is about +0.47 mm/tick. Reobserve after
    # each short group of moves. Each motor command is still <=2 ticks.
    return int(np.clip(round(error/.47),-8,8))


def acquire_from_park(c, gauge, ref, output):
    park_ref=ParkReference(ref,gauge)
    trace = {'kind':'supported_side_acquisition','passed':False,'samples':[]}
    log = output/'acquisition.json'
    start = c.state()
    slack=np.subtract(start['home'],start['goals'])
    ensure(np.all(slack[[0,2,3,4,5]]==0) and 0<=slack[1]<=40,
           '需要从本次未横移的停放姿态启动')
    fixed = external_marker_pixels(cv2.imread(start['frame_paths']['workspace']))
    ensure(len(fixed)>=4,'起点手外板面参考不足')
    cube, rms = read_object(c,gauge)
    trace.update(object_board_m=cube.tolist(),object_rms_px=rms,home=start['home'])

    expected_jaw=start['home'][5]
    def observe(phase):
        time.sleep(.14)
        m=c.measure(park_ref,count=5,timeout=3.)
        s=m['state']
        ensure(fixed_reference_check(cv2.imread(s['frame_paths']['workspace']),{},None,fixed)['passed'],
               '起升过程中板面或手外相机移动')
        ensure(abs(m['q'][5]-expected_jaw)<=8 and m['q'][4]==start['home'][4],
               '夹爪开度或腕旋转发生变化')
        ensure(np.asarray(m['quality']['axis'])[2] < -np.cos(np.deg2rad(20)), '腕部俯仰偏离停放区')
        trace['samples'].append({'phase':phase,'measurement':encode(m)})
        save_json(log,trace)
        print(phase,np.round(m['feature'][:3],1).tolist(),s['goals'],flush=True)
        return m['feature'][:3],m

    f,m=observe('park')
    if slack[1]>0:ensure(-6<=f[2]<=-4,'未回到板边支撑位置')
    check_start(m['q'], f, m['quality']['axis'],cube*1000,gauge)
    z0=f[2];best=z0;stalled=0
    for i in range(24):
        if f[2]>=49:break
        goal=c.state()['goals'].copy()
        if goal[1]-8>=2490:
            goal[1]-=8
        else:
            # At the shoulder stop use only the upward half of the measured
            # elbow probe. Recheck the board after each four-tick segment.
            ensure(45<=f[2]<49 and start['home'][2]-goal[2]<12,
                   '到达起升行程边界')
            goal[2]-=4
        travel=start['home'][1]-goal[1]
        ensure(travel<=208 and goal[1]>=2490,'到达起升行程边界')
        c.ramp(goal)
        f,m=observe('raise' if goal[2]==start['home'][2] else 'elbow_raise')
        ensure(best-3<=f[2]<=80 and abs(f[1]-cube[1]*1000)>=29,'空爪起升方向或间距异常')
        stalled=0 if f[2]>best+1 else stalled+1
        best=max(best,f[2])
        # Supported probe 03 first showed >1 mm lift after ~58 ticks.
        # During take-up require encoder travel, no downward displacement,
        # and visible separation by 64 ticks. Never yaw during this phase.
        if travel<=64:
            ensure(start['home'][1]-m['q'][1]>=travel-16 and f[2]>=z0-1,
                   '停放区肩部未跟随或夹爪继续下压')
        if travel>=64:
            ensure(best-z0>=1 and stalled<=3,'肩部目标改变后未观察到持续抬升')
    ensure(f[2]>=49 and f[2]-z0>=32,'未验证空爪离开停放面')
    trace['clearance_verified']=True
    if abs(expected_jaw-gauge['open_q6'])>8:
        goal=c.state()['goals'].copy()
        ensure(0<gauge['open_q6']-goal[5]<=108,'开度调整超出标定范围')
        goal[5]=expected_jaw=gauge['open_q6']
        c.ramp(goal)
        before=f
        f,m=observe('open')
        ensure(np.linalg.norm(before-f)<=4 and f[2]>=45,'空爪张开时位姿改变')
    initial_error=abs(cube[1]*1000+3-f[1])
    for _ in range(22):
        step=yaw_step(f,cube*1000)
        if not step:break
        goal=c.state()['goals'].copy()
        goal[0]+=step
        ensure(abs(goal[0]-start['home'][0])<=145,'底座到达局部接近边界')
        c.ramp(goal)
        old=f
        f,m=observe('align')
        ensure((f[1]-old[1])*np.sign(step)>=-1 and abs(f[1]-old[1])<=8,
               '底座响应方向或幅度异常')
    ensure(yaw_step(f,cube*1000)==0 and initial_error>=20,'横向接近未完成')
    current,_=read_object(c,gauge)
    ensure(np.linalg.norm(current-cube)<=.003,'起升期间红块位置变化')
    visible_cube_box(cv2.imread(m['state']['frame_paths']['wrist']))
    trace.update(passed=True,final_cube_board_m=current.tolist())
    save_json(log,trace)
    return cube
