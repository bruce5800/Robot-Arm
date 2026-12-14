#!/usr/bin/env python3
"""Empirical camera-measured local joint Jacobian, then return to support.

No URDF, synthetic compensation or learned motor errors. Camera position and
approach tilt are regressed against ACTUAL encoder changes for joints 1..4.
The gripper is empty and ID5 remains fixed throughout.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from calibrate_grasp_cameras import save_json
from local_servo_runtime import Runtime


def estimate(q,f):
    q=np.asarray(q,dtype=float);f=np.asarray(f,dtype=float)
    Q=q-q[0];F=f-f[0]
    if Q.shape[1]!=4 or np.linalg.matrix_rank(Q)<4:raise ValueError('实测关节探测没有覆盖四个独立方向')
    J=np.linalg.lstsq(Q,F,rcond=None)[0].T
    error=Q@J.T-F;singular=np.linalg.svd(J,compute_uv=False)
    rms=float(np.sqrt(np.mean(np.sum(error**2,axis=1))))
    valid=bool(rms<=.0015 and singular[-1]>=1e-5 and singular[-1]/singular[0]>=.015 and singular[0]<.003)
    return J,{'passed':valid,'fit_rms_m_equivalent':rms,'singular_values_m_per_tick':singular.tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',action='store_true');p.add_argument('--gauge',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not a.hardware:raise ValueError('默认不访问硬件，需显式--hardware')
    if a.output.exists():raise ValueError('拒绝覆盖已有运动记录')
    gauge=json.loads(a.gauge.read_text());report={'kind':'measured_local_visual_jacobian','policy_or_grasp_executed':False,
        'physical_grasp_success':False,'torque_off_confirmed':False,'calibration_passed':False,
        'free_space_position95_limit_m':.005,'grasp_position95_limit_unchanged_m':.002}
    rt=None
    try:
        rt=Runtime(gauge,a.output,observation_max_position95_m=.005);rt.arm()
        print('已启动：沿已验证的肩部方向抬升，随后使用相机高度反馈。',flush=True)
        lifted=list(rt.bus.home);lifted[1]-=100;rt.ramp(lifted,label='bootstrap_verified_shoulder_up')
        # After the already verified 100-tick lift, further preparation uses
        # measured camera height. No new step follows an invalid measurement.
        initial=rt.measure('bootstrap_lift_measured')
        while initial['point'][2]<.045:
            if rt.bus.home[1]-rt.bus.goals[1]>=220:raise ValueError('45mm准备高度未在220刻度的抬升包络内达到')
            target=list(rt.bus.goals);target[1]-=10;rt.ramp(target,label='measured_raise_to_20mm')
            initial=rt.measure('bootstrap_height_check')
        aligned=list(rt.bus.goals);aligned[0]=gauge['contact_raw'][0]
        rt.ramp(aligned,label='align_empty_arm_above_work_area')
        opened=list(rt.bus.goals);opened[5]=gauge['open_q6'];rt.ramp(opened,label='empty_open_above_board')
        baseline=rt.measure('baseline');baseline_goals=list(rt.bus.goals)
        print(json.dumps({'baseline_point_m':baseline['point'].tolist(),'baseline_axis':baseline['axis'].tolist()}),flush=True)
        if baseline['point'][2]<.010:raise ValueError('探测起点夹持点高度不足10mm')
        measurements=[baseline]
        for index,direction in [(0,1),(1,-1),(2,-1),(3,1)]:
            target=list(baseline_goals);target[index]+=direction*12
            rt.ramp(target,label=f'probe_joint{index+1}')
            value=rt.measure(f'joint{index+1}_settled');measurements.append(value)
            if value['point'][2]<.007:raise ValueError('探测测得高度低于7mm，停止新的探测')
            rt.ramp(baseline_goals,label=f'return_probe_joint{index+1}')
            measurements.append(rt.measure(f'joint{index+1}_returned'))
            print(f'已完成ID{index+1}的小幅探测与回位',flush=True)
        q=np.array([v['q'][:4] for v in measurements]);f=np.array([v['feature'] for v in measurements])
        J,quality=estimate(q,f)
        report.update(jacobian=J.tolist(),fit_quality=quality,baseline_q=baseline['q'].tolist(),
            baseline_feature=baseline['feature'].tolist(),samples_q=q.tolist(),samples_feature=f.tolist())
        if not quality['passed']:raise ValueError('实测局部雅可比拟合或可观测性未通过')
        # Fresh combination not included in the fit.
        target=list(baseline_goals)
        for index,delta in [(0,10),(1,-10),(2,-10),(3,20)]:target[index]+=delta
        rt.ramp(target,label='heldout_combination');validation=rt.measure('heldout_combination_settled')
        predicted=J@(validation['q'][:4]-baseline['q'][:4]);actual=validation['feature']-baseline['feature']
        error=float(np.linalg.norm(predicted-actual))
        report['validation']={'prediction_error_m_equivalent':error,'actual_delta':actual.tolist(),'predicted_delta':predicted.tolist()}
        report['calibration_passed']=error<=.003
        rt.ramp(baseline_goals,label='return_heldout_combination')
    except Exception as exc:report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if rt is not None:
            try:
                if rt.bus and rt.bus.armed:rt.return_home()
            except Exception as exc:report['return_error']=str(exc)
            rt.close();report['torque_off_confirmed']=rt.torque_off_confirmed
        save_json(a.output/'jacobian.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['samples_q','samples_feature']},ensure_ascii=False,indent=2))
    return 0 if report['calibration_passed'] and report['torque_off_confirmed'] else 2


if __name__=='__main__':main()
