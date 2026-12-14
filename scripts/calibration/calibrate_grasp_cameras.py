#!/usr/bin/env python3
"""ChArUco board generation, camera-only capture and offline intrinsics fitting.

No motor SDK/serial dependency. Intrinsics alone do not authorize robot motion or
establish camera-to-base, wrist hand-eye, table height, TCP or encoder mapping.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SQUARES = (8, 7)
NOMINAL_SQUARE_MM = 20.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def board(square_mm=NOMINAL_SQUARE_MM):
    require(np.isfinite(square_mm) and 5 <= square_mm <= 40, '格长必须为5–40mm')
    return cv2.aruco.CharucoBoard(SQUARES, square_mm / 1000,
        square_mm * .7 / 1000, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    image = board().generateImage((1600, 1400), marginSize=0, borderBits=1)
    require(cv2.imwrite(str(output / 'charuco_8x7_20mm.png'), image), '标定板图像写入失败')
    save_json(output / 'board.json', {'kind': 'charuco', 'squares': SQUARES,
        'square_mm': NOMINAL_SQUARE_MM, 'marker_ratio': .7, 'dictionary': 'DICT_4X4_50',
        'legacy_pattern': False, 'opencv_version': cv2.__version__,
        'printed_scale_verified': False, 'instructions': 'Print PDF A4 at 100%, no fit-to-page; measure 100mm ruler and actual square length.'})


def detect(image, square_mm):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board(square_mm)).detectBoard(image)
    if ids is None or len(ids) < 10:
        return None
    obj = board(square_mm).getChessboardCorners()[ids.reshape(-1)]
    return np.asarray(obj, np.float32), np.asarray(corners, np.float32).reshape(-1, 2)


def distortion_quality(K,distortion,size):
    """Check the actual inverse used by PnP/ray intersection over the image.

    A low calibration reprojection error alone can hide a polynomial that folds
    or cannot be inverted near the image edge. Do not deploy such a model.
    """
    w,h=size
    pixels=np.array([[[x,y]] for y in np.linspace(0,h-1,13) for x in np.linspace(0,w-1,17)],dtype=float)
    rays=cv2.undistortPoints(pixels,np.asarray(K),np.asarray(distortion)).reshape(-1,2)
    back=cv2.projectPoints(np.c_[rays,np.ones(len(rays))],np.zeros(3),np.zeros(3),np.asarray(K),np.asarray(distortion))[0].reshape(-1,2)
    error=np.linalg.norm(back-pixels.reshape(-1,2),axis=1)
    finite=np.isfinite(error).all()
    return {'passed':bool(finite and error.max()<=.25),'grid_wh':[17,13],
            'max_roundtrip_px':float(error.max()) if finite else None,
            'p95_roundtrip_px':float(np.percentile(error,95)) if finite else None,
            'limit_px':.25,'inverse':'cv2.undistortPoints_default_as_used_by_executor'}


def fit_intrinsics(detections, size, *, heldout_mask=None):
    require(len(detections) >= 15, '至少15张有足够角点的不同视角图像；推荐25–30张')
    # Entire held-out views never enter the intrinsic/distortion optimization.
    if heldout_mask is None:heldout_mask=[i%5==0 for i in range(len(detections))]
    require(len(heldout_mask)==len(detections),'保留视角标记长度错误')
    train = [v for v,reserved in zip(detections,heldout_mask) if not reserved]
    held = [v for v,reserved in zip(detections,heldout_mask) if reserved]
    require(len(train)>=10 and len(held)>=3,'至少10个训练视角与3个保留视角')
    objects, pixels = zip(*train)
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(list(objects), list(pixels), size, None, None)
    require(np.isfinite(K).all() and np.isfinite(distortion).all(), '标定数值非有限')
    require(K[0, 0] > 0 and K[1, 1] > 0, '焦距无效')
    held_errors = [];held_pose_failures=[]
    for obj, uv in held:
        try:candidates=cv2.solvePnPGeneric(obj,uv,K,distortion,flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:candidates=(0,(),())
        errors=[]
        for rvec,tvec in zip(candidates[1],candidates[2]):
            rvec,tvec=cv2.solvePnPRefineLM(obj,uv,K,distortion,rvec,tvec)
            if np.min(obj@cv2.Rodrigues(rvec)[0].T+tvec.reshape(3),axis=0)[2]<=0:continue
            predicted=cv2.projectPoints(obj,rvec,tvec,K,distortion)[0].reshape(-1,2)
            errors.append(float(np.sqrt(np.mean(np.sum((uv-predicted)**2,axis=1)))))
        if not errors:held_pose_failures.append(len(held_errors))
        held_errors.append(min(errors) if errors else 1e9)
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rvecs])
    minimum_dot = float(np.clip((normals @ normals.T).min(), -1, 1))
    normal_spread_deg = float(np.degrees(np.arccos(minimum_dot)))
    center_std = np.std([np.mean(p, axis=0) for _, p in detections], axis=0) / size
    problems = []
    if held_pose_failures:problems.append('部分保留视角PnP失败；对应RMS以1e9失败哨兵记录')
    if rms > 1.: problems.append('训练重投影RMS超过1px')
    if max(held_errors) > 1.5: problems.append('保留视角重投影误差超过1.5px')
    if normal_spread_deg < 20: problems.append('标定板倾斜角变化不足20度')
    if min(center_std) < .08: problems.append('标定板在画面水平/垂直分布不足')
    inverse=distortion_quality(K,distortion,size)
    if not inverse['passed']:problems.append('全画面反畸变往返误差超过0.25px或出现非有限值')
    return {'camera_matrix': K.tolist(), 'distortion': distortion.reshape(-1).tolist(),
        'image_size_wh': list(size), 'train_views': len(train), 'heldout_views': len(held),
        'train_rms_px': float(rms), 'heldout_view_rms_px': held_errors,
        'board_normal_spread_deg': normal_spread_deg,
        'normalized_center_std_xy': center_std.tolist(), 'quality_gate_passed': not problems,
        'quality_gate_issues': problems,'distortion_inverse_quality':inverse,'heldout_pose_failures':held_pose_failures,
        'validation_limit': 'Held-out view pose is fitted using that view; reprojection is not an independent metric-accuracy or hand-eye test.',
        'physical_camera_to_base_verified': False, 'deployment_ready': False}


def capture(args):
    require(1 <= args.count <= 40 and .5 <= args.interval <= 3., '采集需1–40组，间隔0.5–3秒')
    spec = importlib.util.spec_from_file_location('camera_only_recorder', ROOT / 'scripts/collection/record_teacher.py')
    recorder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recorder)
    config = recorder.load_cameras(args.cameras_config)
    require(not args.output.exists(), '采集目录已存在；请使用新目录以保留原始照片')
    args.output.mkdir(parents=True)
    if args.backend == 'native':
        sys.path.insert(0, str(ROOT / 'scripts/collection'))
        from native_camera_pair import NativeCameraPair
        pair = NativeCameraPair(config, duration=max(30, min(180, int(args.count*args.interval+25))))
    else:
        pair = recorder.CameraPair(config)
    try:
        save_json(args.output / 'cameras_resolved.json', dict(pair.config, capture_backend=args.backend))
        time.sleep(1.)
        for i in range(args.count):
            frames = pair.latest()
            now = time.monotonic_ns()
            require(all(0 <= now-f['arrival_ns'] <= 150_000_000 for f in frames.values()), '相机帧过期')
            require(max(f['arrival_ns'] for f in frames.values())-min(f['arrival_ns'] for f in frames.values()) <= 100_000_000, '双路帧到达时间差超限')
            sample = args.output / f'{i:03d}'
            sample.mkdir()
            detections = {}
            for name, frame in frames.items():
                path = sample / f'{name}.jpg'
                path.write_bytes(frame['bytes'])
                img = cv2.imdecode(np.frombuffer(frame['bytes'], np.uint8), cv2.IMREAD_COLOR)
                found = detect(img, NOMINAL_SQUARE_MM)
                detections[name] = 0 if found is None else len(found[0])
            save_json(sample / 'timing.json', {name: {k: v for k, v in f.items() if k != 'bytes'} for name, f in frames.items()})
            print(f'{i+1}/{args.count}: 角点数 {detections}', flush=True)
            if i+1 < args.count: time.sleep(args.interval)
        save_json(args.output / 'capture.json', {'motion_commands_sent': False,
            'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'board': 'charuco_8x7_DICT_4X4_50_marker_ratio_0.7', 'count': args.count,
            'timestamp_semantics': 'host arrival; cameras not hardware synchronized'})
    finally:
        pair.close()


def calibrate(args):
    config = json.loads((args.images / 'cameras_resolved.json').read_text())
    camera = next(c for c in config['cameras'] if c['name'] == args.camera)
    views, accepted, rejected, size = [], [], [], None
    exclusions=json.loads(args.exclusions.read_text()) if args.exclusions else {}
    excluded=[];mask=[];source_index=0
    for path in sorted(args.images.glob(f'[0-9][0-9][0-9]/{args.camera}.jpg')):
        selection=path.parent/'selection.json'
        if selection.exists() and json.loads(selection.read_text())['selected_camera']!=args.camera:
            continue
        reserved=source_index%5==0;source_index+=1
        key=path.relative_to(args.images).as_posix()
        if key in exclusions:
            record=exclusions[key]
            require(hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],'排除测量的原图哈希不符')
            excluded.append(dict(record,path=str(path),original_heldout=reserved));continue
        img = cv2.imread(str(path))
        require(img is not None, f'无法解码{path}')
        wh = (img.shape[1], img.shape[0])
        require(size is None or size == wh, '禁止混合分辨率')
        size = wh
        found = detect(img, args.measured_square_mm)
        if found is None:
            rejected.append(str(path)); continue
        views.append(found)
        mask.append(reserved)
        accepted.append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    result = fit_intrinsics(views, size,heldout_mask=mask)
    result.update(kind='physical_camera_intrinsics_candidate', camera=camera,
        measured_square_mm=args.measured_square_mm, accepted_images=accepted, rejected_images=rejected,
        opencv_version=cv2.__version__, printed_scale_confirmation='operator_measured_square_argument')
    result['excluded_invalid_measurements']=excluded
    result['holdout_protocol']='every fifth original camera-selected capture; exclusion does not shift the remaining split'
    require(not args.output.exists(), '拒绝覆盖已有标定结果；请指定新输出文件')
    save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['quality_gate_passed'] else 2


def table_pose(image, intrinsics, square_mm):
    """Camera pose relative to the printed board, never the robot base frame."""
    require(intrinsics.get('quality_gate_passed') is True, '相机内参质量检查尚未通过')
    size = (image.shape[1], image.shape[0])
    require(list(size) == intrinsics['image_size_wh'], '图像分辨率与内参不一致')
    found = detect(image, square_mm)
    require(found is not None, '桌面标定板角点不足')
    obj, uv = found
    K = np.asarray(intrinsics['camera_matrix'], dtype=float)
    distortion = np.asarray(intrinsics['distortion'], dtype=float)
    ok, rvec, tvec = cv2.solvePnP(obj, uv, K, distortion)
    require(ok, '桌面PnP求解失败')
    R = cv2.Rodrigues(rvec)[0]
    predicted = cv2.projectPoints(obj, rvec, tvec, K, distortion)[0].reshape(-1,2)
    errors = np.linalg.norm(predicted-uv,axis=1)
    require(np.all((obj @ R.T+tvec.reshape(3))[:,2] > 0), '桌面标定板落在相机后方')
    require(float(np.sqrt(np.mean(errors**2))) <= 1.5, '桌面外参重投影RMS超过1.5px')
    # ChArUco X is right, Y follows printed rows. Flip Y/Z to define table Z
    # toward the visible printed face, above a flat upward-facing table board.
    camera_from_table = np.eye(4)
    camera_from_table[:3,:3] = R @ np.diag([1.,-1.,-1.])
    camera_from_table[:3,3] = tvec.reshape(3)
    table_from_camera = np.linalg.inv(camera_from_table)
    require(table_from_camera[2,3] > .02, '相机未处于桌面正上侧，需核对标定板朝向')
    return {'camera_from_table': camera_from_table.tolist(),
        'table_from_camera': table_from_camera.tolist(), 'corners': len(obj),
        'rms_px': float(np.sqrt(np.mean(errors**2))), 'max_error_px': float(errors.max()),
        'table_frame_definition': 'origin=outer top-left board corner, X=across columns, Y=opposite printed rows, Z=above printed face',
        'requires_flat_board_on_grasp_surface': True,
        'board_must_remain_fixed': True, 'physical_camera_to_base_verified': False,
        'deployment_ready': False}


def fit_table(args):
    require(not args.output.exists(), '拒绝覆盖已有桌面标定')
    intrinsics = json.loads(args.intrinsics.read_text())
    # Match the native identity/rotation as well as resolution; numeric indices
    # are not accepted as camera identity evidence.
    config = json.loads((args.sample.parent/'cameras_resolved.json').read_text())
    camera = next(c for c in config['cameras'] if c['name']==intrinsics['camera']['name'])
    require(config.get('capture_backend') == 'native', '实机桌面标定需原生唯一ID相机来源')
    for key in ('device_unique_id','rotation','width','height'):
        require(camera[key] == intrinsics['camera'][key], f'标定相机参数发生变化：{key}')
    path = args.sample/f"{camera['name']}.jpg"
    image = cv2.imread(str(path))
    require(image is not None, '桌面照片无法解码')
    result = table_pose(image,intrinsics,intrinsics['measured_square_mm'])
    result.update(kind='camera_to_printed_table_candidate',camera=camera,
        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        intrinsics_sha256=hashlib.sha256(args.intrinsics.read_bytes()).hexdigest())
    save_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    gen = subs.add_parser('board')
    gen.add_argument('--output', type=Path, default=ROOT / 'output/calibration')
    cap = subs.add_parser('capture')
    cap.add_argument('--cameras-config', type=Path, default=ROOT / 'configs/cameras.real_grasp.local.json')
    cap.add_argument('--output', type=Path, required=True)
    cap.add_argument('--count', type=int, default=30)
    cap.add_argument('--interval', type=float, default=2.)
    cap.add_argument('--backend', choices=('native','opencv'), default='native')
    fit = subs.add_parser('intrinsics')
    fit.add_argument('--images', type=Path, required=True)
    fit.add_argument('--camera', choices=('workspace', 'wrist'), required=True)
    fit.add_argument('--measured-square-mm', type=float, required=True)
    fit.add_argument('--output', type=Path, required=True)
    fit.add_argument('--exclusions',type=Path,help='带原图哈希和物理无效原因的显式排除清单；保留原始图像')
    plane = subs.add_parser('table')
    plane.add_argument('--intrinsics',type=Path,required=True)
    plane.add_argument('--sample',type=Path,required=True,help='拍摄固定桌面标定板的一组编号目录')
    plane.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'board': generate(args.output)
    elif args.command == 'capture': capture(args)
    elif args.command == 'intrinsics': return calibrate(args)
    else: fit_table(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
