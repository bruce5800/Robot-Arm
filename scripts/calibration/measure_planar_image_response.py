#!/usr/bin/env python3
"""Four-axis small image response probes in an already supervised session."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import cv2
from calibrate_grasp_cameras import save_json
from planar_image_servo import PlanarReference,estimate_jacobian
from supervised_image_client import SessionClient
from supervised_metric_servo import MetricReference
from measure_local_jacobian import estimate as estimate_metric
from image_grasp_geometry import visible_cube_box


def serializable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:serializable(v) for k,v in value.items()}
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True);p.add_argument('--gauge',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--amplitude',type=int,choices=(12,24),default=12)
    p.add_argument('--metric',action='store_true',help='同一同步图像使用通过独立角点检查的三维夹持点/方向特征')
    a=p.parse_args()
    if a.output.exists():raise ValueError('拒绝覆盖实测数据')
    a.output.mkdir(parents=True);c=SessionClient(a.session);gauge=json.loads(a.gauge.read_text())
    reference=MetricReference(gauge,maximum_position95_m=.005) if a.metric else PlanarReference(gauge)
    report={'kind':'empirical_metric_response' if a.metric else 'empirical_planar_image_response','physical_grasp_success':False,'passed':False,'measurements':[]}
    baseline_goals=None
    try:
        initial=c.measure(reference);baseline_goals=list(initial['state']['goals'])
        report['measurements'].append(serializable(initial));values=[initial]
        # ID1 positive moves the target left in this fixed, calibrated wrist
        # orientation (verified by the prior single-axis probes). Probe toward
        # the image centre rather than needlessly losing the board at an edge.
        box,_=visible_cube_box(cv2.imread(initial['state']['frame_paths']['wrist']))
        base_direction=-1 if (box[0]+box[1])/2<320 else 1
        report['base_probe_direction']=base_direction
        for index,direction in [(0,base_direction),(1,-1),(2,-1),(3,-1)]:
            target=baseline_goals.copy();target[index]+=a.amplitude*direction;c.ramp(target)
            value=c.measure(reference);values.append(value);report['measurements'].append(serializable(value))
            print(json.dumps({'joint':index+1,'actual_q_delta':(value['q']-initial['q']).tolist(),
                              'feature_delta_px':(value['feature']-initial['feature']).tolist()}),flush=True)
            c.ramp(baseline_goals);value=c.measure(reference);values.append(value);report['measurements'].append(serializable(value))
            save_json(a.output/'report.json',report)
        q=np.array([v['q'][:4] for v in values]);features=np.array([v['feature'] for v in values])
        if a.metric:J,quality=estimate_metric(q,features/1000)
        else:J,quality=estimate_jacobian(q,features)
        report.update(jacobian=J.tolist(),quality=quality,baseline_goals=baseline_goals,baseline_feature=initial['feature'].tolist())
        if not quality['passed']:raise ValueError('图像响应拟合或可观测性未通过')
        target=baseline_goals.copy()
        for index,delta in [(0,8),(1,-8),(2,-8),(3,8)]:target[index]+=delta
        c.ramp(target);validation=c.measure(reference)
        predicted=(J*1000 if a.metric else J)@(validation['q'][:4]-initial['q'][:4]);actual=validation['feature']-initial['feature']
        error=float(np.sqrt(np.mean((actual-predicted)**2)))
        if a.metric:
            error=float(np.linalg.norm(actual-predicted))
            report.update(prediction_error_mm_equivalent=error,validation=serializable(validation),passed=error<=3.)
        else:report.update(heldout_rms_px=error,validation=serializable(validation),passed=error<=2.)
        if a.metric:
            save_json(a.output/'metric_fit.json',{'jacobian':J.tolist(),'quality':dict(quality,passed=bool(quality['passed'] and report['passed'])),
                'q':q.tolist(),'features':(features/1000).tolist(),'independent_validation_mm':error,
                'feature_layout':'position_mm_and_encoder_pitch'})
        c.ramp(baseline_goals)
    except Exception as exc:
        report.update(error=str(exc),passed=False)
        if baseline_goals is not None:
            try:c.ramp(baseline_goals);report['returned_to_probe_start']=True
            except Exception as back:report['return_error']=str(back)
    finally:save_json(a.output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['measurements','validation']},ensure_ascii=False),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
