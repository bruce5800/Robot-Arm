"""Known 20mm cube on a board, including in-plane cube rotation."""
import cv2
import numpy as np
from image_grasp_geometry import visible_cube_box


def bbox(pose,K,D,center,yaw=0.):
    c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    corners=np.array([[x,y,z] for x in (-.01,.01) for y in (-.01,.01) for z in (-.01,.01)])@R.T+center
    camera=corners@pose[:3,:3].T+pose[:3,3]
    if camera[:,2].min()<.02:raise ValueError('方块位于相机后方')
    uv=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    return np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min(),uv[:,1].max()])


def fit_on_plane(box,pose,K,D):
    uv=np.array([[[(box[0]+box[1])/2,(box[2]+box[3])/2]]])
    ray=np.r_[cv2.undistortPoints(uv,K,D).reshape(2),1.]
    inverse=np.linalg.inv(pose);origin=inverse[:3,3];direction=inverse[:3,:3]@ray
    if abs(direction[2])<.1:raise ValueError('射线与桌面接近平行')
    initial=(origin+direction*((.010-origin[2])/direction[2]))[:2]
    candidates=[]
    for angle in np.deg2rad([-40,-25,-10,0,10,25,40]):
        x=np.r_[initial,angle]
        def projected(v):return bbox(pose,K,D,np.r_[v[:2],.01],v[2])
        for _ in range(30):
            predicted=projected(x);error=box-predicted
            eps=np.array([.0001,.0001,.001]);J=np.column_stack([(projected(x+np.eye(3)[i]*eps[i])-predicted)/eps[i] for i in range(3)])
            step=np.linalg.solve(J.T@J+np.diag([1.,1.,.01]),J.T@error)
            x+=np.clip(step,[-.003,-.003,-.08],[.003,.003,.08]);x[2]=np.clip(x[2],-np.pi/4,np.pi/4)
            if np.linalg.norm(step[:2])<1e-7 and abs(step[2])<1e-5:break
        rms=float(np.sqrt(np.mean((projected(x)-box)**2)))
        if -.01<x[0]<.17 and -.15<x[1]<.01:candidates.append((rms,x.copy()))
    if not candidates:raise ValueError('红块不在板面工作区')
    candidates.sort(key=lambda v:v[0]);error,best=candidates[0]
    if error>2.:raise ValueError(f'旋转方块几何拟合失败：{error:.2f}px')
    plausible=[v[1][:2] for v in candidates if v[0]<=max(.5,error+.15)]
    if len(plausible)>1 and np.max(np.linalg.norm(np.asarray(plausible)-best[:2],axis=1))>.002:
        raise ValueError('方块旋转歧义导致中心位置差超过2mm')
    return np.r_[best[:2],.01],{'rms_px':error,'yaw_rad':float(best[2]),'candidate_count':len(candidates)}


def visible_in_volume(image,pose,intrinsics,*,target_xy=None,maximum_height=.04):
    T=pose['camera_from_board'];K=np.asarray(intrinsics['camera_matrix']);D=np.asarray(intrinsics['distortion'])
    xbounds=(0.,.16) if target_xy is None else (max(0.,target_xy[0]-.04),min(.16,target_xy[0]+.04))
    ybounds=(-.14,0.) if target_xy is None else (max(-.14,target_xy[1]-.04),min(0.,target_xy[1]+.04))
    corners=np.array([[x,y,z] for x in xbounds for y in ybounds for z in (0.,maximum_height)])
    camera=corners@T[:3,:3].T+T[:3,3];uv=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    mask=np.zeros(image.shape[:2],np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(uv.astype(np.float32)).astype(np.int32),255)
    # Warm illumination can give the dark printed squares high HSV saturation.
    # Keep red/pink highlights, but reject their low absolute red-green contrast.
    im=image.copy()
    im[(mask==0)|(cv2.subtract(image[:,:,2],image[:,:,1])<40)]=0
    box,area=visible_cube_box(im,minimum_area=100)
    return box,area


def detect_on_board(image,pose,intrinsics):
    T=pose['camera_from_board'];K=np.asarray(intrinsics['camera_matrix']);D=np.asarray(intrinsics['distortion'])
    box,area=visible_in_volume(image,pose,intrinsics)
    center,quality=fit_on_plane(box,T,K,D)
    return center,dict(quality,box=box.tolist(),area_px=area)


def attachment_consistent(reference_box,reference_area,box,area):
    """A held cube stays fixed in wrist coordinates during a verified tool lift.

    This condition alone is not success: the executor also requires measured
    tool lift, external object displacement, fixed board, blocked jaw and a
    sustained interval. A single monocular bounding box cannot certify height.
    """
    before=np.asarray(reference_box);after=np.asarray(box)
    wh0=before[[1,3]]-before[[0,2]];wh1=after[[1,3]]-after[[0,2]]
    center0=(before[[1,3]]+before[[0,2]])/2;center1=(after[[1,3]]+after[[0,2]])/2
    return bool(np.max(abs(center1-center0))<=8 and np.all((wh1/wh0>=.85)&(wh1/wh0<=1.15))
                and .7<=area/reference_area<=1.3)
