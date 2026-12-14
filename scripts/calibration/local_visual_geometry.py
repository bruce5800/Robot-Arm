"""Measured board/camera geometry for a bounded local visual servo.

No robot FK, motor writes or simulator state. The board is the metric frame.
"""
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/simulation'))
from vision_goal import fit_cube_xy,red_box,project


def board_pose(image,intrinsics):
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board=cv2.aruco.CharucoBoard((8,7),.02,.014,dictionary)
    corners,ids,marker_corners,marker_ids=cv2.aruco.CharucoDetector(board).detectBoard(image)
    method='charuco'
    if ids is not None and len(ids)>=6:
        obj=board.getChessboardCorners()[ids.reshape(-1)].astype(np.float64)
        uv=corners.reshape(-1,2).astype(np.float64)
    else:
        params=cv2.aruco.DetectorParameters();params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
        marker_corners,marker_ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(image)
        lookup={int(i):p for i,p in zip(board.getIds().reshape(-1),board.getObjPoints())}
        matched=[] if marker_ids is None else [(lookup[int(i)],p.reshape(4,2)) for i,p in zip(marker_ids.reshape(-1),marker_corners) if int(i) in lookup]
        if not matched:raise ValueError('未检测到可用标定板标记')
        obj=np.concatenate([m[0] for m in matched]).astype(np.float64)
        uv=np.concatenate([m[1] for m in matched]).astype(np.float64);method='aruco_marker_corners'
    return planar_pose(obj,uv,intrinsics,method)


def planar_pose(obj,uv,intrinsics,method='charuco'):
    # OpenCV checkVector requires contiguous storage for strided even/odd sets.
    obj=np.ascontiguousarray(obj,dtype=float);uv=np.ascontiguousarray(uv,dtype=float)
    if obj.shape!=(len(obj),3) or uv.shape!=(len(obj),2):raise ValueError('板面角点形状或数量不匹配')
    if len(obj)<4 or np.linalg.matrix_rank(obj-obj.mean(axis=0))<2:raise ValueError('角点共线，无法确定板面位姿')
    if cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))<400:raise ValueError('可见标记覆盖太小')
    K=np.asarray(intrinsics['camera_matrix'],dtype=float);D=np.asarray(intrinsics['distortion'],dtype=float)
    valid=[]
    for flag in (cv2.SOLVEPNP_IPPE,cv2.SOLVEPNP_SQPNP):
        candidates=cv2.solvePnPGeneric(obj,uv,K,D,flags=flag)
        for r,t in zip(candidates[1],candidates[2]):
            if not np.isfinite(r).all() or not np.isfinite(t).all():continue
            r,t=cv2.solvePnPRefineLM(obj,uv,K,D,r.copy(),t.copy())
            R=cv2.Rodrigues(r)[0]
            if np.min((obj@R.T+t.reshape(3))[:,2])<=.005:continue
            T=np.eye(4);T[:3,:3]=R@np.diag([1.,-1.,-1.]);T[:3,3]=t.reshape(3)
            if np.linalg.inv(T)[2,3]<=.015:continue
            predicted=cv2.projectPoints(obj,r,t,K,D)[0].reshape(-1,2)
            error=float(np.sqrt(np.mean(np.sum((uv-predicted)**2,axis=1))))
            valid.append((error,T,r,t))
    if not valid:raise ValueError('标定板位姿方向无效')
    error,T,r,t=min(valid,key=lambda item:item[0])
    if error>1.5:raise ValueError(f'板面位姿误差{error:.2f}px超过1.5px')
    J=cv2.projectPoints(obj,r,t,K,D)[1][:,:6]
    singular=np.linalg.svd(J,compute_uv=False)
    if singular[-1]/singular[0]<1e-8:raise ValueError('角点几何退化，位姿不可观测')
    covariance=np.linalg.inv(J.T@J)*max(1.,error)**2
    return {'camera_from_board':T,'board_from_camera':np.linalg.inv(T),'rms_px':error,
            'points':len(obj),'method':method,'image_points':uv,'rvec_cv':r.reshape(3),
            'pose_covariance_cv':covariance,'object_points':obj}


def pose_precision(pose,point_board,*,position_limit_m=.002,axis_limit_deg=3.):
    """Conditional linearized 95% ellipsoid; excludes paper/TCP/systematic bias."""
    r=np.asarray(pose['rvec_cv']);R=cv2.Rodrigues(r)[0]
    point=np.asarray(point_board)*[1.,-1.,-1.];axis=np.array([0.,0.,1.])
    point_J=np.column_stack([(cv2.Rodrigues(r+np.eye(3)[i]*1e-6)[0]@point-R@point)/1e-6 for i in range(3)])
    axis_J=np.column_stack([(cv2.Rodrigues(r+np.eye(3)[i]*1e-6)[0]@axis-R@axis)/1e-6 for i in range(3)])
    A=np.c_[point_J,np.eye(3)];B=np.c_[axis_J,np.zeros((3,3))];C=pose['pose_covariance_cv']
    position95=float(np.sqrt(max(0.,np.linalg.eigvalsh(A@C@A.T)[-1]))*2.7955)
    axis95=float(np.degrees(np.sqrt(max(0.,np.linalg.eigvalsh(B@C@B.T)[-1]))*2.7955))
    return {'passed':position95<=position_limit_m and axis95<=axis_limit_deg,'position95_m':position95,'axis95_deg':axis95,
            'position_limit_m':position_limit_m,
            'axis_limit_deg':axis_limit_deg,
            'pixel_noise_floor_px':1.,'systematic_accuracy_verified':False}


def board_inliers(obj,uv,K,D):
    """Sparse planar samples can be singular for SQPnP. Keep identical gates."""
    for method in (cv2.SOLVEPNP_SQPNP,cv2.SOLVEPNP_ITERATIVE):
        try:
            ok,_,_,idx=cv2.solvePnPRansac(obj,uv,K,D,flags=method,
                iterationsCount=300,reprojectionError=2.,confidence=.999)
        except cv2.error:
            continue
        if ok and idx is not None and len(idx)>=max(10,.7*len(obj)):
            return np.sort(idx.reshape(-1))
    return np.empty(0,dtype=int)


def charuco_pose_groups(image,intrinsics,*,reference_board_m=None,max_position95_m=.002,max_axis95_deg=3.,combine=False):
    """Two disjoint corner groups, each spanning multiple squares.

    A four-corner single tag has weak tilt observability near a frontal view.
    Groups provide a rigidity check without calibrating a different TCP per tag.
    """
    b=cv2.aruco.CharucoBoard((8,7),.02,.014,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    parameters=cv2.aruco.CharucoParameters()
    parameters.cameraMatrix=np.asarray(intrinsics['camera_matrix'],dtype=float)
    parameters.distCoeffs=np.asarray(intrinsics['distortion'],dtype=float)
    # The other adjacent marker may be hidden by the gripper. Interpolated
    # corners still need geometric agreement and two independent pose groups.
    parameters.minMarkers=1
    corners,ids,_,_=cv2.aruco.CharucoDetector(b,parameters).detectBoard(image)
    method='charuco'
    if combine or ids is None or len(ids)<10:
        detector=cv2.aruco.DetectorParameters();detector.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
        mc,mi,_=cv2.aruco.ArucoDetector(b.getDictionary(),detector).detectMarkers(image)
        lookup={int(i):v for i,v in zip(b.getIds().reshape(-1),b.getObjPoints())}
        items=[] if mi is None else sorted([(int(i),v.reshape(4,2)) for i,v in zip(mi.reshape(-1),mc) if int(i) in lookup])
        if len(items)<2:raise ValueError('可用完整参考码不足')
        obj=np.concatenate([lookup[i] for i,_ in items]);uv=np.concatenate([v for _,v in items])
        marker_keys=np.array([4*i+j for i,_ in items for j in range(4)])
        method='aruco_encoded_corners'
        if len(items)==2 or combine:
            # At the side of the board the wrist can see two tags and only
            # a few checker intersections. Only include subpixel corners
            # observed in this frame. Keep the same RANSAC and precision gates.
            if ids is None or len(ids)<2:raise ValueError('板边可见角点不足10个')
            obj=np.vstack([obj,b.getChessboardCorners()[ids.reshape(-1)]])
            uv=np.vstack([uv,corners.reshape(-1,2)])
            marker_keys=np.r_[marker_keys,1000+ids.reshape(-1)]
            method='aruco_and_charuco'
        ids=marker_keys
    else:
        order=np.argsort(ids.reshape(-1));obj=b.getChessboardCorners()[ids.reshape(-1)[order]];uv=corners.reshape(-1,2)[order];ids=ids.reshape(-1)[order]
    kept=board_inliers(obj.astype(float),uv.astype(float),parameters.cameraMatrix,parameters.distCoeffs)
    if len(kept)<10 or len(kept)<.7*len(obj):raise ValueError('遮挡或角点冲突过多：至少10点且70%角点须满足2px几何一致性')
    rejected=ids.reshape(-1)[np.setdiff1d(np.arange(len(obj)),kept)].tolist()
    detected=len(obj);obj,uv=obj[kept],uv[kept]
    result={'full':planar_pose(obj,uv,intrinsics,method),
            'even':planar_pose(obj[::2],uv[::2],intrinsics,method+'_disjoint_even'),
            'odd':planar_pose(obj[1::2],uv[1::2],intrinsics,method+'_disjoint_odd')}
    result['full'].update(detected_corners=detected,rejected_corner_ids=rejected,inlier_fraction=len(kept)/detected)
    reference=np.array([obj[:,0].mean(),-obj[:,1].mean(),.01]) if reference_board_m is None else reference_board_m
    precision=pose_precision(result['full'],reference,position_limit_m=max_position95_m,axis_limit_deg=max_axis95_deg)
    if not precision['passed']:raise ValueError('角点不足以约束夹持点：条件位置95%%界限%.1fmm/方向%.1f度'%(precision['position95_m']*1000,precision['axis95_deg']))
    result['full']['conditional_precision']=precision
    return result


def camera_geometry(pose,intrinsics,*,board_from_policy=None):
    T=pose['board_from_camera']
    if board_from_policy is not None:T=np.linalg.inv(board_from_policy)@T
    return {'position':T[:3,3].copy(),'rotation':T[:3,:3]@np.diag([1.,-1.,-1.]),
        'size':(intrinsics['image_size_wh'][1],intrinsics['image_size_wh'][0]),
        'camera_matrix':np.asarray(intrinsics['camera_matrix']),
        'distortion':np.asarray(intrinsics['distortion'])}


def cube_measurement(image,pose,intrinsics):
    # Exclude red cables, clothes and skin outside the known board volume.
    geometry=camera_geometry(pose,intrinsics)
    volume=np.array([[x,y,z] for x in (0.,.16) for y in (-.14,0.) for z in (0.,.02)])
    hull=cv2.convexHull(project(volume,geometry).astype(np.float32)).astype(np.int32)
    mask=np.zeros(image.shape[:2],dtype=np.uint8);cv2.fillConvexPoly(mask,hull,255)
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);rgb[mask==0]=0
    found=red_box(rgb)
    if found is None:raise ValueError('未检测到红色方块')
    box,area=found
    if area<20:raise ValueError('红色目标像素不足')
    xy,error=fit_cube_xy(box,geometry,cube_side_m=.020)
    if not (-.02<xy[0]<.18 and -.16<xy[1]<.02):raise ValueError('红色目标不在标定板工作区')
    if error>2.:raise ValueError(f'20mm方块几何拟合误差过大：{error:.2f}px')
    return {'center_board_m':np.r_[xy,.010],'rms_px':error,'box':box,'area':area}


def measured_tool(pose,point_camera,axis_camera):
    T=pose['board_from_camera']
    return (T@np.r_[point_camera,1.])[:3],T[:3,:3]@axis_camera


def gauge_consistency(gauge):
    """Independent tags must agree on the SAME rigid camera-to-tool vector.

    These are diagnostic gates, not a certification of metric accuracy. Per-tag
    offsets must never hide disagreement due to bent paper or ambiguous PnP.
    """
    refs=list(gauge.get('rigid_groups',gauge.get('local_markers',{})).values())
    if len(refs)<2:raise ValueError('夹持点基准至少需要两个独立参考码')
    points=np.asarray([r['point_camera_m'] for r in refs],dtype=float)
    axes=np.asarray([r['approach_axis_camera'] for r in refs],dtype=float)
    if points.shape!=(len(refs),3) or axes.shape!=points.shape or not np.isfinite(points).all() or not np.isfinite(axes).all():
        raise ValueError('局部基准包含无效向量')
    lengths=np.linalg.norm(axes,axis=1)
    if np.any(lengths<.99) or np.any(lengths>1.01):raise ValueError('局部基准方向未归一化')
    axes=axes/lengths[:,None]
    position_spread=float(np.max(np.linalg.norm(points[:,None]-points[None,:],axis=2)))
    angle_spread=float(np.degrees(np.arccos(np.clip(np.min(axes@axes.T),-1,1))))
    issues=[]
    if position_spread>.004:issues.append(f'同一夹持点的码间差异{position_spread*1000:.1f}mm超过4mm')
    if angle_spread>3.:issues.append(f'同一夹持方向的码间差异{angle_spread:.1f}度超过3度')
    point=np.median(points,axis=0);axis=np.median(axes,axis=0);axis/=np.linalg.norm(axis)
    return {'passed':not issues,'issues':issues,'marker_count':len(refs),
            'max_pair_position_m':position_spread,'max_pair_axis_deg':angle_spread,
            'point_camera_m':point.tolist(),'approach_axis_camera':axis.tolist(),
            'metric_accuracy_verified':False}


def require_consistent_gauge(gauge):
    result=gauge_consistency(gauge)
    if not result['passed']:raise ValueError('；'.join(result['issues']))
    return result


def marker_poses(image,intrinsics,*,minimum_area=400):
    """Independent local marker planes, avoiding a warped whole-sheet plane."""
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board=cv2.aruco.CharucoBoard((8,7),.02,.014,dictionary)
    params=cv2.aruco.DetectorParameters();params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    corners,ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(image)
    lookup={int(i):p for i,p in zip(board.getIds().reshape(-1),board.getObjPoints())}
    K=np.asarray(intrinsics['camera_matrix'],dtype=float);D=np.asarray(intrinsics['distortion'],dtype=float)
    results={}
    if ids is None:return results
    for marker_id,uv in zip(ids.reshape(-1),corners):
        marker_id=int(marker_id)
        if marker_id not in lookup:continue
        uv=uv.reshape(4,2).astype(np.float64);area=abs(cv2.contourArea(uv.astype(np.float32)))
        if area<minimum_area:continue
        obj=lookup[marker_id].astype(np.float64)
        solutions=cv2.solvePnPGeneric(obj,uv,K,D,flags=cv2.SOLVEPNP_IPPE);valid=[]
        for r,t in zip(solutions[1],solutions[2]):
            r,t=cv2.solvePnPRefineLM(obj,uv,K,D,r,t)
            R=cv2.Rodrigues(r)[0];T=np.eye(4);T[:3,:3]=R@np.diag([1.,-1.,-1.]);T[:3,3]=t.reshape(3)
            if np.linalg.inv(T)[2,3]<=.015:continue
            error=float(np.sqrt(np.mean(np.sum((cv2.projectPoints(obj,r,t,K,D)[0].reshape(-1,2)-uv)**2,axis=1))))
            if error<=1.5:valid.append((error,T))
        if valid:
            error,T=min(valid,key=lambda item:item[0])
            results[str(marker_id)]={'camera_from_board':T,'board_from_camera':np.linalg.inv(T),
                'rms_px':error,'area_px':area,'points':4,'method':'single_local_marker','image_points':uv}
    return results


def local_tool_measurement(image,intrinsics,gauge,*,max_position95_m=.002,max_axis95_deg=3.,observations_override=None):
    rigid=require_consistent_gauge(gauge)
    grouped='rigid_groups' in gauge
    observations=observations_override
    if observations is None:
        observations=charuco_pose_groups(image,intrinsics,max_position95_m=max_position95_m,max_axis95_deg=max_axis95_deg) if grouped else marker_poses(image,intrinsics)
    estimates=[]
    for key,reference in gauge.get('rigid_groups',gauge.get('local_markers',{})).items():
        if key not in observations:continue
        pose=observations[key]
        point,axis=measured_tool(pose,np.array(rigid['point_camera_m']),np.array(rigid['approach_axis_camera']))
        estimates.append((point,axis,key,pose['rms_px']))
    if len(estimates)<2:raise ValueError('至少需要两个已标定的局部参考码，单码不足以核对定位')
    xyz=np.median([v[0] for v in estimates],axis=0)
    spread=max(float(np.linalg.norm(v[0]-xyz)) for v in estimates)
    if spread>.004:raise ValueError(f'局部参考码测量分歧{spread*1000:.1f}mm超过4mm')
    axis=np.median([v[1] for v in estimates],axis=0);axis/=np.linalg.norm(axis)
    precision=pose_precision(observations['full'],xyz,position_limit_m=max_position95_m,axis_limit_deg=max_axis95_deg) if grouped else None
    if grouped and not precision['passed']:raise ValueError('当前夹持点的视觉位姿不确定性过大')
    quality={'marker_ids':[v[2] for v in estimates],'spread_m':spread,'max_rms_px':max(v[3] for v in estimates),'conditional_precision':precision}
    if grouped:
        quality['tracking_seed']={'object_points':observations['full']['object_points'].tolist(),
                                  'image_points':observations['full']['image_points'].tolist()}
    return xyz,axis,quality
