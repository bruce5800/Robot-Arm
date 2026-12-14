"""Image features for a fixed printed board; offline, no motor dependency.

Features are projections of four virtual board points around the target cube.
They require no live PnP or robot FK. Homography extrapolation and corner noise
are explicitly bounded. This is preparation geometry, not grasp verification.
"""
import cv2
import numpy as np


def correspondences(image,K=None,D=None):
    board=cv2.aruco.CharucoBoard((8,7),.02,.014,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    charuco=cv2.aruco.CharucoParameters();charuco.minMarkers=1
    if K is not None:charuco.cameraMatrix=K;charuco.distCoeffs=D
    cc,ci,_,_=cv2.aruco.CharucoDetector(board,charuco).detectBoard(image)
    if ci is not None and len(ci)>=10:
        return board.getChessboardCorners()[ci.reshape(-1),:2].astype(float),cc.reshape(-1,2).astype(float)
    params=cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    corners,ids,_=cv2.aruco.ArucoDetector(board.getDictionary(),params).detectMarkers(image)
    lookup={int(i):p[:,:2] for i,p in zip(board.getIds().reshape(-1),board.getObjPoints())}
    items=[] if ids is None else [(int(i),c.reshape(4,2)) for i,c in zip(ids.reshape(-1),corners) if int(i) in lookup]
    if len(items)<3:raise ValueError('图像反馈需要至少3个完整参考码')
    obj=np.concatenate([lookup[i] for i,_ in items]).astype(float)
    uv=np.concatenate([p for _,p in items]).astype(float)
    return obj,uv


def project(H,xy):
    uv=cv2.perspectiveTransform(np.asarray(xy,dtype=float).reshape(-1,1,2),H).reshape(-1,2)
    if not np.isfinite(uv).all():raise ValueError('无效平面投影')
    return uv


def fit_features(obj,uv,points,K,D,*,max_noise95_px=5.):
    obj=np.asarray(obj,dtype=float);uv=np.asarray(uv,dtype=float)
    if len(obj)<10 or np.linalg.matrix_rank(obj-obj.mean(0))<2:raise ValueError('平面特征点不足或共线')
    normalized=cv2.undistortPoints(uv.reshape(-1,1,2),K,D,P=K).reshape(-1,2)
    # RANSAC seed uses 3px; the refined RMS and propagated feature-noise gates
    # below remain stricter. This avoids a minimal 4-point seed losing a valid
    # 1px-noise view while retaining explicit rejection of wrong board corners.
    H,mask=cv2.findHomography(obj,normalized,cv2.RANSAC,3.,maxIters=4000,confidence=.999)
    kept=np.zeros(len(obj),dtype=bool) if mask is None else mask.reshape(-1).astype(bool)
    if H is None or kept.sum()<10 or kept.mean()<.7:raise ValueError('平面特征几何一致性不足')
    obj,normalized=obj[kept],normalized[kept]
    if cv2.contourArea(cv2.convexHull(normalized.astype(np.float32)))<1000:raise ValueError('参考码覆盖面积不足')
    H=cv2.findHomography(obj,normalized,0)[0]
    residual=project(H,obj)-normalized
    rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
    if rms>1.5:raise ValueError('平面特征残差超过1.5px')
    features=project(H,points).reshape(-1)
    # Finite-difference covariance of the estimated target features. Noise floor
    # is one undistorted pixel; paper/camera systematics remain unverified.
    derivative=[]
    for i in range(len(obj)*2):
        perturbed=normalized.copy();perturbed.flat[i]+=.05
        Hi=cv2.findHomography(obj,perturbed,0)[0]
        derivative.append((project(Hi,points).reshape(-1)-features)/.05)
    J=np.array(derivative).T
    noise95=float(2.7955*np.sqrt(np.linalg.eigvalsh(J@J.T).max())*max(1.,rms))
    if noise95>max_noise95_px:raise ValueError(f'目标投影外推不确定性过大：{noise95:.1f}px')
    return features,{'rms_px':rms,'inliers':len(obj),'noise95_px':noise95,
                     'systematic_accuracy_verified':False,'live_pnp_used':False}


class PlanarReference:
    def __init__(self,gauge,*,target_board=None):
        self.gauge=gauge
        intr=gauge['intrinsics']['wrist']
        self.K=np.asarray(intr['camera_matrix']);self.D=np.asarray(intr['distortion'])
        source=np.asarray(gauge['cube_reference_board_m'])
        self.target=source if target_board is None else np.asarray(target_board)
        # Board feature coordinates use the printed CV convention (y down).
        self.points=np.array([[self.target[0]+x,-self.target[1]+y] for x,y in [(-.010,-.010),(.010,-.010),(.010,.010),(-.010,.010)]])
        from pathlib import Path
        from local_visual_geometry import charuco_pose_groups
        image=cv2.imread(str(Path(gauge['source_attempt'])/'wrist.jpg'))
        if image is None:raise ValueError('手动轻夹参考照片缺失')
        self.source_pose=charuco_pose_groups(image,intr,reference_board_m=source+[0,.003,0])['full']['camera_from_board']
        self.source_object=source

    def desired(self,height_m):
        if not .010<=height_m<=.065:raise ValueError('准备目标高度超出10–65mm')
        T=self.source_pose.copy()
        # Same camera orientation, translated with the cube and above contact.
        delta=self.target-self.source_object+np.array([0.,0.,height_m-.010])
        T[:3,3]-=T[:3,:3]@delta
        xyz=np.c_[self.points[:,0],-self.points[:,1],np.zeros(4)]
        camera=xyz@T[:3,:3].T+T[:3,3]
        if camera[:,2].min()<=.02:raise ValueError('目标投影在相机后方')
        normalized=camera[:,:2]/camera[:,2,None]
        pixels=normalized@self.K[:2,:2].T+self.K[:2,2]
        return pixels.reshape(-1)

    def observe(self,image,*,max_noise95_px=5.):
        obj,uv=correspondences(image,self.K,self.D)
        return fit_features(obj,uv,self.points,self.K,self.D,max_noise95_px=max_noise95_px)


def estimate_jacobian(q,features):
    q=np.asarray(q,dtype=float);features=np.asarray(features,dtype=float)
    Q=q-q[0];F=features-features[0]
    if Q.ndim!=2 or Q.shape[1]!=4 or np.linalg.matrix_rank(Q)<4:raise ValueError('需要四轴独立实际反馈')
    J=np.linalg.lstsq(Q,F,rcond=None)[0].T
    singular=np.linalg.svd(J,compute_uv=False)
    rms=float(np.sqrt(np.mean((Q@J.T-F)**2)))
    passed=bool(singular[-1]>.02 and singular[0]<10 and singular[-1]/singular[0]>.008 and rms<1.5)
    return J,{'passed':passed,'rms_px_per_component':rms,'singular_px_per_tick':singular.tolist()}


def bounded_step(J,current,desired,*,maximum=2):
    J=np.asarray(J,dtype=float);error=np.asarray(desired)-np.asarray(current)
    if J.shape!=(8,4) or error.shape!=(8,) or not np.isfinite(J).all() or not np.isfinite(error).all():
        raise ValueError('图像控制器维度或数值无效')
    singular=np.linalg.svd(J,compute_uv=False)
    if singular[-1]<.02 or singular[-1]/singular[0]<.008:raise ValueError('图像控制方向退化')
    delta=np.linalg.solve(J.T@J+.05*np.eye(4),J.T@error)
    delta*=min(1.,maximum/max(np.max(abs(delta)),1e-9))
    step=np.rint(delta).astype(int)
    if not np.any(step) and np.max(abs(error))>2.5:
        # Coordinate search avoids truncation stalls, with the same improvement
        # check as the full DLS step; no unchecked minimum velocity.
        candidates=[np.eye(4,dtype=int)[i]*s for i in range(4) for s in (-1,1)]
        step=min(candidates,key=lambda d:np.linalg.norm(error-J@d))
    before=float(np.linalg.norm(error));after=float(np.linalg.norm(error-J@step))
    if np.any(step) and after>=before:raise ValueError('局部图像模型没有预测到误差下降')
    return step,{'predicted_error_before_px':before,'predicted_error_after_px':after}
