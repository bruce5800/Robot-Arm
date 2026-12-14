#!/usr/bin/env python3
"""Offline diagnostic: remove assumptions about shoulder/elbow signs and zeros.

All original attempts and their chronological holdouts remain frozen. Select
the best candidate on TRAINING only. Never deploy or change robot configuration.
"""
import argparse
import itertools
import json
from pathlib import Path
import time
import cv2
import numpy as np
from calibrate_grasp_cameras import ROOT,save_json
import robot_eye_geometry as m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--poses',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('保留已有候选，请使用新文件')
    manifest=json.loads(a.inputs.read_text());records=manifest['accepted']
    raw=np.array([json.loads((a.poses/v['attempt']/'attempt.json').read_text())['student']['positions'] for v in records])
    observed=np.array([v['eye_from_world'] for v in records]);held=np.array([v['heldout'] for v in records]);train=~held
    chain=m.urdf_chain(ROOT/'apps/student_playground/public/URDF/genkiarm.urdf');fits=[];started=time.monotonic()
    for s2,s3,s4 in itertools.product((1,-1),repeat=3):
        signs=[-1,s2,s3,s4,-1]
        for o2,o3 in itertools.product((0.,-np.pi/2,np.pi/2),repeat=2):
            offsets=np.array([0.,o2,o3,0.,0.])
            try:
                A,B=m.seed_transforms([m.fk(chain,q,signs,offsets) for q in raw[train]],observed[train])
                x=m.optimize(m.pack(A,B,offsets),chain,raw[train],observed[train],signs,offset_limit=np.pi)
                t,r=m.pose_errors(x,chain,raw[train],observed[train],signs)
                fits.append((float(np.mean(t*t+r*r)),x,signs))
            except (ValueError,cv2.error,np.linalg.LinAlgError):continue
        best=min(fits,key=lambda v:v[0])
        print(json.dumps({'completed_sign':signs,'candidate_count':len(fits),'best_training_score':best[0],'elapsed_s':time.monotonic()-started}),flush=True)
    score,x,signs=min(fits,key=lambda v:v[0]);A,B,offset=m.unpack(x)
    tt,tr=m.pose_errors(x,chain,raw[train],observed[train],signs);ht,hr=m.pose_errors(x,chain,raw[held],observed[held],signs)
    result={'kind':'broad_encoder_zero_sign_search_diagnostic','deployment_ready':False,
        'input_manifest':str(a.inputs),'hardware_accessed':False,'physical_grasp_success':False,
        'selection':'Training score only, entire original held-out attempts unchanged',
        'candidate_count':len(fits),'offset_search_bound_rad':float(np.pi),
        'urdf_sign_first5':signs,'urdf_offset_rad_first5':offset.tolist(),
        'external_camera_from_base':A.tolist(),'camera_from_hand':B.tolist(),
        'training_score':score,'train_translation_mm':tt.tolist(),'train_rotation_deg':tr.tolist(),
        'heldout_translation_mm':ht.tolist(),'heldout_rotation_deg':hr.tolist(),
        'residual_limits_passed':bool(ht.max()<=3. and hr.max()<=1.5),'elapsed_s':time.monotonic()-started}
    save_json(a.output,result)
    print(json.dumps({k:result[k] for k in ['candidate_count','urdf_sign_first5','urdf_offset_rad_first5','residual_limits_passed','elapsed_s']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
