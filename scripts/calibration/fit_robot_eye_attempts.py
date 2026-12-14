#!/usr/bin/env python3
"""Offline dual-camera hand-eye fit. Moving-board coordinates cancel per pair.

The external camera and robot base must remain fixed relative to each other.
All original attempts and rejection reasons are retained. No device access.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_grasp_cameras import ROOT,save_json,table_pose
from robot_eye_geometry import urdf_chain,fit_robot_eye


def reconstruct(root,*,world_frame='external_camera',wrist_intrinsics=None):
    k=json.loads((root/'intrinsics.json').read_text())
    if wrist_intrinsics is not None:k['wrist']=json.loads(wrist_intrinsics.read_text())
    raw,observed,accepted,rejected=[],[],[],[]
    # Freeze list at entry; future incoming attempts do not enter this result.
    files=sorted(root.glob('attempt_[0-9][0-9][0-9]/attempt.json'))
    for index,file in enumerate(files):
        record=json.loads(file.read_text());folder=file.parent
        try:
            if record['student']['torque']!=[0]*6:raise ValueError('学生扭矩不是全关')
            poses={}
            for name,intr in k.items():
                if record['frames'][name]['device_unique_id']!=intr['camera']['device_unique_id']:raise ValueError('相机唯一ID不符')
                poses[name]=table_pose(cv2.imread(str(folder/f'{name}.jpg')),intr,20.)
            # C_eye <- board <- C_external. Board motion cancels exactly for a
            # rigid board observed simultaneously by two fixed-identity cameras.
            T=np.asarray(poses['wrist']['camera_from_table'])
            if world_frame=='external_camera':T=T@np.linalg.inv(np.asarray(poses['workspace']['camera_from_table']))
            raw.append(record['student']['positions']);observed.append(T)
            accepted.append({'attempt':folder.name,'record_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                'original_pose_capture_accepted':record['accepted'],
                'rms_px':{n:p['rms_px'] for n,p in poses.items()},
                'original_index':index,'heldout':index%5==0,'eye_from_world':T.tolist()})
        except (ValueError,cv2.error) as exc:rejected.append({'attempt':folder.name,'reason':str(exc)})
    return raw,observed,accepted,rejected,len(files)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--world-frame',choices=('external_camera','fixed_table'),default='external_camera')
    p.add_argument('--fit-geometry',action='store_true')
    p.add_argument('--wrist-intrinsics',type=Path,help='显式使用新候选；保留原始内参文件不变')
    a=p.parse_args()
    if a.output.exists():raise ValueError('拒绝覆盖已有候选')
    q,T,accepted,rejected,count=reconstruct(a.poses,world_frame=a.world_frame,wrist_intrinsics=a.wrist_intrinsics)
    span=(np.ptp(q,axis=0)[:5]*360/4096).tolist() if q else None
    manifest={'kind':'dual_camera_relative_robot_eye_input','attempt_count':count,'accepted':accepted,
        'rejected':rejected,'joint_span_deg':span,'world_frame':a.world_frame,
        'reference_assumption':('external camera fixed to robot base; board may move rigidly between synchronized pairs' if a.world_frame=='external_camera' else 'board and robot base fixed relative to each other'),
        'reprojection_rms_limit_px':1.5,'intrinsics_sha256':hashlib.sha256((a.poses/'intrinsics.json').read_bytes()).hexdigest(),
        'hardware_motion_executed':False,'deployment_ready':False}
    if a.wrist_intrinsics:manifest['wrist_intrinsics_override']={'path':str(a.wrist_intrinsics),'sha256':hashlib.sha256(a.wrist_intrinsics.read_bytes()).hexdigest()}
    manifest['holdout_protocol']='Every fifth ORIGINAL attempt before filtering; camera refit uses the same held-out manual attempts.'
    save_json(a.output.with_suffix('.inputs.json'),manifest)
    print(json.dumps({'accepted':len(q),'rejected':len(rejected),'joint_span_deg':span}),flush=True)
    chain=urdf_chain(ROOT/'apps/student_playground/public/URDF/genkiarm.urdf')
    result=fit_robot_eye(chain,q,T,fit_geometry=a.fit_geometry,heldout_mask=[v['heldout'] for v in accepted])
    if a.world_frame=='external_camera':result['external_camera_from_base']=result.pop('table_from_base')
    result['world_frame']=a.world_frame
    result['board_motion_compensated_by_dual_camera']=a.world_frame=='external_camera'
    result['input_manifest']=str(a.output.with_suffix('.inputs.json'))
    result['input_manifest_sha256']=hashlib.sha256(a.output.with_suffix('.inputs.json').read_bytes()).hexdigest()
    save_json(a.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['quality_gate_passed'] else 2


if __name__=='__main__':raise SystemExit(main())
