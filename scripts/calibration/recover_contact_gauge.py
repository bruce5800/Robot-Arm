#!/usr/bin/env python3
"""Reconstruct a saved manual contact using synchronized current measurements.

Never rewrites the failed attempt. Re-estimates the cube AND board in that pair
instead of assuming the earlier cube/board pixels remained fixed while handled.
No camera, serial, motor or learned-policy access.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from calibrate_grasp_cameras import ROOT,save_json,distortion_quality
from local_visual_geometry import board_pose,cube_measurement,charuco_pose_groups,require_consistent_gauge
from audit_local_gauge import external_marker_pixels


def reconstruct(attempt,robot,cameras,intrinsics,empty_closed_q6):
    record=json.loads((attempt/'attempt.json').read_text());sample=record['student'];q=sample['positions']
    if sample['torque']!=[0]*6:raise ValueError('原始采样并非全轴无扭矩')
    if any(not j['student_range'][0]<=value<=j['student_range'][1] for j,value in zip(robot['joints'],q)):
        raise ValueError('关节读数越界')
    if q[5]<empty_closed_q6+25:raise ValueError('未形成20mm方块所需的实际夹口')
    frames=record['frames'];arrivals=[v['arrival_ns'] for v in frames.values()]
    if max(arrivals)-min(arrivals)>100_000_000 or any(abs(t-sample['read_end_ns'])>100_000_000 for t in arrivals):
        raise ValueError('相机与关节时间配对超过100ms')
    for camera in cameras['cameras']:
        name=camera['name'];k=intrinsics[name];frame=frames[name]
        if frame['device_unique_id']!=camera['device_unique_id'] or k['camera']['device_unique_id']!=camera['device_unique_id']:
            raise ValueError('相机身份不一致')
        if frame['pixel_geometry']!='full_frame_resized_before_rotation' or [frame['width'],frame['height']]!=k['image_size_wh']:
            raise ValueError('像素几何不一致')
        if not k['quality_gate_passed'] or not distortion_quality(k['camera_matrix'],k['distortion'],k['image_size_wh'])['passed']:
            raise ValueError('内参验证未通过')
    images={name:cv2.imread(str(attempt/f'{name}.jpg')) for name in ('workspace','wrist')}
    external=board_pose(images['workspace'],intrinsics['workspace'])
    cube=cube_measurement(images['workspace'],external,intrinsics['workspace']);reference=cube['center_board_m']
    virtual=reference+[0.,.003,0.]
    poses=charuco_pose_groups(images['wrist'],intrinsics['wrist'],reference_board_m=virtual)
    refs={}
    for key,p in poses.items():
        if key=='full':continue
        T=p['camera_from_board'];point=(T@np.r_[virtual,1.])[:3]
        if not .015<np.linalg.norm(point)<.25:raise ValueError('夹持点到相机距离异常')
        refs[key]={'point_camera_m':point.tolist(),'approach_axis_camera':(-T[:3,2]).tolist(),
                   'rms_px':p['rms_px'],'points':p['points']}
    gauge={'kind':'manual_20mm_local_visual_tool_gauge','rigid_groups':refs}
    rigid=require_consistent_gauge(gauge)
    gauge.update(point_camera_m=rigid['point_camera_m'],approach_axis_camera=rigid['approach_axis_camera'],
        rigid_consistency=rigid,conditional_precision=poses['full']['conditional_precision'],
        cube_reference_board_m=reference.tolist(),cube_side_m=.02,cube_fit_rms_px=cube['rms_px'],
        virtual_clearance_board_m=[0.,.003,0.],contact_raw=q,contact_q6=q[5],empty_closed_q6=empty_closed_q6,
        manual_contact_reference=True,operator_downward_grasp_required=True,
        board_pose_rms_px=poses['full']['rms_px'],
        corner_detection={key:poses['full'][key] for key in ['detected_corners','rejected_corner_ids','inlier_fraction']},
        frozen_external_camera_from_board=external['camera_from_board'].tolist(),
        frozen_external_marker_pixels=external_marker_pixels(images['workspace']),
        source_attempt=str(attempt),source_original_accepted=record['accepted'],source_original_error=record.get('error'),
        reconstruction='new intrinsics; same-pair measured cube and board; observability and split-group checks',
        reconstructed_offline=True,robot_config=robot,cameras_config=cameras,intrinsics=intrinsics,
        input_hashes={str(attempt/name):hashlib.sha256((attempt/name).read_bytes()).hexdigest() for name in ['attempt.json','workspace.jpg','wrist.jpg']},
        quality_protocol={'minimum_inlier_corners':10,'minimum_inlier_fraction':.7,'ransac_px':2.,'reprojection_rms_px':1.5,
                          'conditional_position95_m':.002,'conditional_axis95_deg':3.,'split_position_m':.004,'split_axis_deg':3.},
        physical_grasp_verified=False,autonomous_grasp_success=False,motion_commands_sent=False,deployment_ready=False)
    return gauge


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--robot-config',type=Path,default=ROOT/'configs/robot.local.json')
    p.add_argument('--cameras-config',type=Path,default=ROOT/'configs/cameras.real_grasp.local.json')
    p.add_argument('--workspace-intrinsics',type=Path,required=True);p.add_argument('--wrist-intrinsics',type=Path,required=True)
    p.add_argument('--empty-closed-q6',type=int,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('保留旧测量，请使用新输出目录')
    intr={n:json.loads(getattr(a,n+'_intrinsics').read_text()) for n in ('workspace','wrist')}
    r=reconstruct(a.attempt,json.loads(a.robot_config.read_text()),json.loads(a.cameras_config.read_text()),intr,a.empty_closed_q6)
    r['intrinsic_provenance']={n:str(getattr(a,n+'_intrinsics')) for n in ('workspace','wrist')}
    a.output.mkdir(parents=True)
    save_json(a.output/'contact_gauge.json',r)
    images=a.output/'manual_contact_images';images.mkdir()
    for name in ('workspace','wrist'):shutil.copyfile(a.attempt/f'{name}.jpg',images/f'{name}.jpg')
    print(json.dumps({k:r[k] for k in ['contact_raw','cube_reference_board_m','rigid_consistency','conditional_precision','corner_detection','motion_commands_sent']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
