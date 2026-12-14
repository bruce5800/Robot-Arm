"""Direct tracking from a validated board image, without cumulative drift."""
import cv2
import numpy as np
from local_visual_geometry import board_inliers,planar_pose


def track_groups(seed_gray,current_gray,object_points,image_points,intrinsics):
    obj=np.asarray(object_points,dtype=float);p0=np.asarray(image_points,dtype=np.float32).reshape(-1,1,2)
    if len(obj)<10:raise ValueError('跟踪起点少于10个已知角点')
    p1,status,_=cv2.calcOpticalFlowPyrLK(seed_gray,current_gray,p0,None,winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    if p1 is None:raise ValueError('棋盘前向跟踪失败')
    back,back_status,_=cv2.calcOpticalFlowPyrLK(current_gray,seed_gray,p1,None,winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    if back is None:raise ValueError('棋盘反向跟踪失败')
    uv=p1.reshape(-1,2);h,w=current_gray.shape
    kept=status.reshape(-1).astype(bool)&back_status.reshape(-1).astype(bool)
    kept&=np.linalg.norm(back.reshape(-1,2)-p0.reshape(-1,2),axis=1)<=.5
    kept&=(uv[:,0]>=12)&(uv[:,0]<w-12)&(uv[:,1]>=12)&(uv[:,1]<h-12)
    if kept.sum()<10 or kept.mean()<.5:raise ValueError('遮挡后可靠角点跟踪不足')
    obj,uv=obj[kept],uv[kept]
    K=np.asarray(intrinsics['camera_matrix']);D=np.asarray(intrinsics['distortion'])
    valid=board_inliers(obj,uv,K,D)
    if len(valid)<10 or len(valid)<.7*len(obj):raise ValueError('跟踪角点几何一致性不足10点/70%')
    obj,uv=obj[valid],uv[valid]
    return {'full':planar_pose(obj,uv,intrinsics,'tracked_known_board'),
            'even':planar_pose(obj[::2],uv[::2],intrinsics,'tracked_disjoint_even'),
            'odd':planar_pose(obj[1::2],uv[1::2],intrinsics,'tracked_disjoint_odd')}
