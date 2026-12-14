"""Object-relative image servo features from a saved manual light grasp.

No live checkerboard/hand-eye/FK required. Assumptions: the same 20mm rigid cube,
camera fixed to wrist, and encoder-controlled pitch near the reference pose.
The output is an object-relative geometry proxy, not independently measured XYZ.
"""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from local_visual_geometry import charuco_pose_groups
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'simulation'))

SIDE=.02
CORNERS=np.array([[x,y,z] for x in (-.01,.01) for y in (-.01,.01) for z in (-.01,.01)])
EEF_REFERENCE=np.array([.155,.003,.010])


def projected_bbox(center,rotation,intrinsics):
    points=CORNERS@np.asarray(rotation).T+center
    if points[:,2].min()<.015:raise ValueError('方块投影过近或位于相机后方')
    uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),np.asarray(intrinsics['camera_matrix']),np.asarray(intrinsics['distortion']))[0].reshape(-1,2)
    return np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min(),uv[:,1].max()])


def fit_center(box,rotation,intrinsics,initial=None):
    K=np.asarray(intrinsics['camera_matrix']);D=np.asarray(intrinsics['distortion'])
    if initial is None:
        depth=K[0,0]*SIDE/max(box[1]-box[0],1)+.01
        ray=cv2.undistortPoints(np.array([[[(box[0]+box[1])/2,(box[2]+box[3])/2]]]),K,D).reshape(2)
        initial=np.r_[ray*depth,depth]
    center=np.asarray(initial,dtype=float).copy()
    for _ in range(24):
        predicted=projected_bbox(center,rotation,intrinsics);error=box-predicted
        J=np.column_stack([(projected_bbox(center+np.eye(3)[i]*.0001,rotation,intrinsics)-predicted)/.0001 for i in range(3)])
        step=np.linalg.solve(J.T@J+np.eye(3)*1e-3,J.T@error)
        center+=np.clip(step,-.005,.005)
        if np.linalg.norm(step)<1e-7:break
    rms=float(np.sqrt(np.mean((projected_bbox(center,rotation,intrinsics)-box)**2)))
    if not .035<center[2]<.30 or rms>2.:raise ValueError(f'已知20mm红块图像拟合失败：{rms:.2f}px')
    return center,rms


def visible_cube_box(image,*,minimum_area=400):
    # Wrist LEDs turn the red cube pink/magenta. The synthetic RGB ratio mask
    # drops most of that face; hue/saturation keep it without accepting white.
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);hue,sat,val=cv2.split(hsv)
    mask=(((hue<=14)|(hue>=155))&(sat>=55)&(val>=50)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if count<=1:raise ValueError('未检测到红块')
    index=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,width,height,area=stats[index]
    box=np.array([x-.5,x+width-.5,y-.5,y+height-.5]);h,w=image.shape[:2]
    if area<minimum_area:raise ValueError('红块像素面积不足')
    if box[0]<3 or box[1]>w-4 or box[2]<3 or box[3]>h-4:raise ValueError('红块被画面边界裁切')
    ratio=(box[1]-box[0])/(box[3]-box[2])
    if not .4<ratio<2.:raise ValueError('红色物体外形不符合参考方块')
    return box,int(area)


class ImageReference:
    def __init__(self,gauge):
        self.gauge=gauge;self.intrinsics=gauge['intrinsics']['wrist']
        self.source=Path(gauge['source_attempt'])/'wrist.jpg'
        image=cv2.imread(str(self.source))
        if image is None:raise ValueError('参考轻夹原图缺失')
        pose=charuco_pose_groups(image,self.intrinsics,reference_board_m=np.array(gauge['cube_reference_board_m'])+[0,.003,0])['full']
        self.rotation=pose['camera_from_board'][:3,:3]
        self.box,self.area=visible_cube_box(image)
        # Relative box alignment does not require an exact full-cube silhouette
        # model (LED highlights and partial finger occlusion alter that box).
        # Use the measured reference depth only to scale the proxy in metres.
        point=np.asarray(gauge['point_camera_m'])-self.rotation@np.array([0.,.003,0.])
        self.depth_reference=float(point[2])
        self.half_depth=float(np.max(abs(CORNERS@self.rotation[2,:])))
        K=np.asarray(self.intrinsics['camera_matrix']);D=np.asarray(self.intrinsics['distortion'])
        ray=cv2.undistortPoints(np.array([[[(self.box[0]+self.box[1])/2,(self.box[2]+self.box[3])/2]]]),K,D).reshape(2)
        self.center=np.r_[ray*self.depth_reference,self.depth_reference]
        self.last_center=None
        self.pitch_sum=sum(gauge['contact_raw'][1:4])

    def observe(self,image):
        box,area=visible_cube_box(image)
        widths=np.array([box[1]-box[0],box[3]-box[2]])
        reference_widths=np.array([self.box[1]-self.box[0],self.box[3]-self.box[2]])
        scale=float(np.sqrt(np.prod(reference_widths/widths)))
        shape_error=float(abs(np.log((widths/reference_widths)[0]/(widths/reference_widths)[1])))
        if shape_error>.15:raise ValueError('红块可见外形与参考不一致，可能被遮挡或朝向变化')
        depth=self.half_depth+(self.depth_reference-self.half_depth)*scale
        if not .035<depth<.30:raise ValueError('红块相对深度超出准备区间')
        K=np.asarray(self.intrinsics['camera_matrix']);D=np.asarray(self.intrinsics['distortion'])
        ray=cv2.undistortPoints(np.array([[[(box[0]+box[1])/2,(box[2]+box[3])/2]]]),K,D).reshape(2)
        center=np.r_[ray*depth,depth]
        if self.last_center is not None and np.linalg.norm(center-self.last_center)>.020:raise ValueError('红块测量跳变超过20mm')
        self.last_center=center.copy()
        delta=-self.rotation.T@(center-self.center)
        return {'proxy_eef_m':EEF_REFERENCE+delta,'center_camera_m':center,
                'box':box,'area_px':area,'shape_error':shape_error,'scale_reference_over_live':scale,
                'alignment_pixel_error':float(np.max(abs(box-self.box))),
                'uses_live_board':False,'independent_metric_accuracy_verified':False}
