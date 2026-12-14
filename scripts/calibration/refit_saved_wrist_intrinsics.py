#!/usr/bin/env python3
"""Refit all measurable saved wrist views with fixed chronological holdouts.

No camera/device access; no image selection based on reprojection performance.
Original guided exclusions remain hash checked. All manual attempts, including
previously rejected robot-eye captures, contribute when corners are measurable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from calibrate_grasp_cameras import detect,fit_intrinsics,save_json


def refit(guided,manual,exclusions):
    config=json.loads((guided/'cameras_resolved.json').read_text())
    camera=next(c for c in config['cameras'] if c['name']=='wrist')
    records=[];views=[];mask=[];source_index=0
    def accept(path,reserved,source):
        image=cv2.imread(str(path))
        if image is None or image.shape[:2]!=(480,640):raise ValueError('图像缺失或几何不一致：'+str(path))
        found=detect(image,20.)
        record={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'source':source,'heldout':reserved,'measurable':found is not None}
        records.append(record)
        if found is not None:views.append(found);mask.append(reserved)
    for path in sorted(guided.glob('[0-9][0-9][0-9]/wrist.jpg')):
        if json.loads((path.parent/'selection.json').read_text())['selected_camera']!='wrist':continue
        reserved=source_index%5==0;source_index+=1;key=path.relative_to(guided).as_posix()
        timing=json.loads((path.parent/'timing.json').read_text())['wrist']
        if timing['device_unique_id']!=camera['device_unique_id']:raise ValueError('相机唯一ID改变')
        if key in exclusions:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=exclusions[key]['sha256']:raise ValueError('排除原图哈希不符')
            records.append(dict(path=str(path),excluded=exclusions[key],heldout=reserved));continue
        accept(path,reserved,'guided')
    for index,path in enumerate(sorted(manual.glob('attempt_[0-9][0-9][0-9]/wrist.jpg'))):
        frame=json.loads((path.parent/'attempt.json').read_text())['frames']['wrist']
        if frame['device_unique_id']!=camera['device_unique_id'] or frame['pixel_geometry']!='full_frame_resized_before_rotation':
            raise ValueError('手动姿态原图相机身份或像素几何不一致')
        accept(path,index%5==0,'all_manual_attempts')
    result=fit_intrinsics(views,(640,480),heldout_mask=mask)
    result.update(kind='physical_camera_intrinsics_candidate',camera=camera,measured_square_mm=20.,
        source_records=records,opencv_version=cv2.__version__,
        holdout_protocol='Every fifth original guided capture before exclusions; every fifth original manual attempt before detectability filtering.',
        fresh_nearfield_images_used_for_fitting=False,physical_grasp_success=False)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--guided',type=Path,required=True);p.add_argument('--manual',type=Path,required=True)
    p.add_argument('--exclusions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('拒绝覆盖原始标定')
    r=refit(a.guided,a.manual,json.loads(a.exclusions.read_text()));save_json(a.output,r)
    print(json.dumps({k:v for k,v in r.items() if k not in ['source_records']},ensure_ascii=False,indent=2))
    return 0 if r['quality_gate_passed'] else 2


if __name__=='__main__':raise SystemExit(main())
