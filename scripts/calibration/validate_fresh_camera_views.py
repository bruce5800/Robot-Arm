#!/usr/bin/env python3
"""Validate frozen camera intrinsics against all first five fresh pose attempts.

Attempt images are retained before pose quality filtering. No fitting of camera
intrinsics, no selecting successful captures, no device access or motion.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from calibrate_grasp_cameras import detect,save_json


def image_error(image,intrinsics):
    if image is None or [image.shape[1],image.shape[0]]!=intrinsics['image_size_wh']:
        raise ValueError('图像无效或分辨率不匹配')
    found=detect(image,20.)
    if found is None:raise ValueError('角点不足10个')
    obj,uv=found
    K=np.asarray(intrinsics['camera_matrix']);D=np.asarray(intrinsics['distortion'])
    ok,r,t=cv2.solvePnP(obj,uv,K,D)
    if not ok:raise ValueError('PnP失败')
    predicted=cv2.projectPoints(obj,r,t,K,D)[0].reshape(-1,2)
    e=np.linalg.norm(predicted-uv,axis=1)
    return {'rms_px':float(np.sqrt(np.mean(e**2))),'max_error_px':float(e.max()),'corners':len(obj)}


def validate(root):
    intrinsics=json.loads((root/'intrinsics.json').read_text())
    attempts=sorted(root.glob('attempt_[0-9][0-9][0-9]'))[:5]
    if len(attempts)!=5:raise ValueError('必须等待最初5次不同稳定姿态尝试，不筛选失败样本')
    result={'kind':'frozen_intrinsics_five_fresh_attempts','uses_all_first_five_attempts':True,
        'intrinsics_refitted':False,'intrinsics_sha256':hashlib.sha256((root/'intrinsics.json').read_bytes()).hexdigest(),
        'cameras':{},'hardware_motion_executed':False,'deployment_ready':False}
    for name,k in intrinsics.items():
        checks=[]
        for folder in attempts:
            p=folder/f'{name}.jpg';attempt=json.loads((folder/'attempt.json').read_text())
            check={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                'pose_capture_accepted':attempt['accepted']}
            try:
                if attempt['frames'][name]['device_unique_id']!=k['camera']['device_unique_id']:
                    raise ValueError('相机唯一ID不符')
                check.update(image_error(cv2.imread(str(p)),k))
                check['passed']=check['rms_px']<=1.5
            except ValueError as exc:check.update(passed=False,error=str(exc))
            checks.append(check)
        result['cameras'][name]={'passed':all(c['passed'] for c in checks),'checks':checks}
    result['passed']=all(v['passed'] for v in result['cameras'].values())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('拒绝覆盖既有验证结果')
    result=validate(a.poses);save_json(a.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
