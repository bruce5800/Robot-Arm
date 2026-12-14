#!/usr/bin/env python3
"""Offline audit of a manual tool gauge and fixed external-camera reference."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from calibrate_grasp_cameras import board,save_json
from local_visual_geometry import gauge_consistency


def external_marker_pixels(image):
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params=cv2.aruco.DetectorParameters();params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    corners,ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(image)
    if ids is None:return {}
    return {str(int(i)):uv.reshape(4,2).tolist() for i,uv in zip(ids.reshape(-1),corners) if 0<=int(i)<28}


def fixed_reference_check(image,intrinsics,camera_from_board,reference_pixels=None):
    observed=external_marker_pixels(image)
    if reference_pixels is not None:
        shared=sorted(set(observed)&set(reference_pixels))
        if len(shared)<2:raise ValueError('至少需要两个共同参考码核查板面和相机是否移动')
        error=np.linalg.norm(np.asarray([observed[k] for k in shared])-np.asarray([reference_pixels[k] for k in shared]),axis=2).reshape(-1)
        median,p95=float(np.median(error)),float(np.percentile(error,95))
        return {'passed':median<=1.5 and p95<=3.,'corner_count':len(error),'method':'raw_reference_pixel_comparison',
                'median_pixel_drift':median,'p95_pixel_drift':p95}
    lookup={int(i):p for i,p in zip(board().getIds().reshape(-1),board().getObjPoints())}
    obj=[];pixels=[]
    for key,uv in observed.items():
        if int(key) in lookup:obj.extend(lookup[int(key)]);pixels.extend(uv)
    if len(obj)<8:raise ValueError('至少需要两个参考码核查板面和相机是否移动')
    T=np.asarray(camera_from_board)@np.diag([1.,-1.,-1.,1.])
    expected=cv2.projectPoints(np.asarray(obj),cv2.Rodrigues(T[:3,:3])[0],T[:3,3],
        np.asarray(intrinsics['camera_matrix']),np.asarray(intrinsics['distortion']))[0].reshape(-1,2)
    error=np.linalg.norm(expected-np.asarray(pixels),axis=1)
    median,p95=float(np.median(error)),float(np.percentile(error,95))
    return {'passed':median<=1.5 and p95<=3.,'corner_count':len(obj),
            'median_pixel_drift':median,'p95_pixel_drift':p95,
            'interpretation':'Fixed camera/board reference consistency; failure can mean relative motion, deformation or bad baseline.'}


def audit(gauge,current_image=None):
    rigid=gauge_consistency(gauge)
    result={'kind':'local_tool_gauge_audit','rigid_camera_to_tool':rigid,
            'physical_motion_executed':False,'physical_grasp_success':False,'deployment_ready':False}
    if current_image is not None:
        result['fixed_external_reference']=fixed_reference_check(current_image,gauge['intrinsics']['workspace'],
            gauge['frozen_external_camera_from_board'],gauge.get('frozen_external_marker_pixels'))
    result['usable_for_motion']=rigid['passed'] and result.get('fixed_external_reference',{}).get('passed',False)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gauge',type=Path,required=True);p.add_argument('--current-workspace',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('保留旧报告，请使用新输出路径')
    image=None
    if a.current_workspace:
        image=cv2.imread(str(a.current_workspace))
        if image is None:raise ValueError('当前图像读取失败')
    result=audit(json.loads(a.gauge.read_text()),image)
    result['provenance']={'gauge':str(a.gauge),'current_workspace':str(a.current_workspace) if a.current_workspace else None}
    save_json(a.output,result);print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['usable_for_motion'] else 2


if __name__=='__main__':raise SystemExit(main())
