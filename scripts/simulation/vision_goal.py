"""RGB-only localization of the known red 25mm cube on a known table plane.

Calibration is synthetic and exact. This is an explicit geometric perception
front end, NOT end-to-end learned localization or simulator object-pose access.
"""
import numpy as np
import cv2

HALF=.0125
CORNERS=np.array([[x,y,z] for x in (-HALF,HALF) for y in (-HALF,HALF) for z in (-HALF,HALF)])


def red_box(image):
    rgb=np.asarray(image);r,g,b=rgb[:,:,0].astype(float),rgb[:,:,1].astype(float),rgb[:,:,2].astype(float)
    mask=((r>40)&(r>1.8*g)&(r>1.8*b)).astype(np.uint8)
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    if n<=1:return None
    i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);x,y,w,h,area=stats[i]
    if area<16 or w<3 or h<3:return None
    return np.array([x-.5,x+w-.5,y-.5,y+h-.5],dtype=float),int(area)


def project(points,camera):
    xyz=(np.asarray(points)-camera['position'])@camera['rotation']
    depth=-xyz[:,2]
    if np.any(depth<=1e-6):
        raise ValueError('projected object must be in front of the camera')
    if 'camera_matrix' in camera:
        K=np.asarray(camera['camera_matrix'],dtype=float)
        distortion=np.asarray(camera['distortion'],dtype=float)
        uv,_=cv2.projectPoints(xyz*np.array([1.,-1.,-1.]),np.zeros(3),np.zeros(3),K,distortion)
        return uv.reshape(-1,2)
    h,w=camera['size'];f=.5*h/np.tan(np.deg2rad(camera['fovy']/2))
    uv=np.stack(((w-1)/2+f*xyz[:,0]/depth,(h-1)/2-f*xyz[:,1]/depth),axis=1)
    return uv


def cube_half_size(side_m):
    if not np.isfinite(side_m) or not .005 <= side_m <= .1:
        raise ValueError('cube side must be finite and between 5 and 100 mm')
    return float(side_m)/2


def projected_box(xy,camera,*,cube_side_m=.025):
    half=cube_half_size(cube_side_m)
    corners=CORNERS*(half/HALF)
    uv=project(corners+np.r_[xy,half],camera)
    return np.array([uv[:,0].min(),uv[:,0].max(),uv[:,1].min(),uv[:,1].max()])


def fit_cube_xy(box,camera,*,cube_side_m=.025):
    half=cube_half_size(cube_side_m)
    u=(box[0]+box[1])/2;v=(box[2]+box[3])/2
    if 'camera_matrix' in camera:
        K=np.asarray(camera['camera_matrix'],dtype=float)
        distortion=np.asarray(camera['distortion'],dtype=float)
        normalized=cv2.undistortPoints(np.array([[[u,v]]]),K,distortion).reshape(2)
        ray=camera['rotation']@np.r_[normalized[0],-normalized[1],-1.]
    else:
        h,w=camera['size'];f=.5*h/np.tan(np.deg2rad(camera['fovy']/2))
        ray=camera['rotation']@np.array([(u-(w-1)/2)/f,-(v-(h-1)/2)/f,-1.])
    if abs(ray[2])<1e-6:
        raise ValueError('camera ray is parallel to the table plane')
    distance=(half-camera['position'][2])/ray[2]
    if distance<=0:
        raise ValueError('table plane is behind the camera')
    xy=(camera['position']+distance*ray)[:2]
    for _ in range(10):
        predicted=projected_box(xy,camera,cube_side_m=cube_side_m);error=box-predicted
        J=np.stack([(projected_box(xy+np.eye(2)[j]*.0001,camera,cube_side_m=cube_side_m)-predicted)/.0001 for j in range(2)],axis=1)
        step=np.linalg.solve(J.T@J+np.eye(2)*1e-3,J.T@error)
        xy+=np.clip(step,-.005,.005)
        if np.linalg.norm(step)<1e-7:break
    residual=float(np.sqrt(np.mean((box-projected_box(xy,camera,cube_side_m=cube_side_m))**2)))
    return xy,residual


class CubeTracker:
    def __init__(self,*,cube_side_m=.025):
        cube_half_size(cube_side_m)
        self.cube_side_m=cube_side_m
        self.xy=None;self.last_quality=np.zeros(2);self.last_visible=np.zeros(2)
    def update(self,images,calibrations,*,locked=False):
        observations=[];quality=[];visible=[]
        for name in ('workspace','wrist'):
            found=red_box(images[name]);visible.append(float(found is not None))
            if found is None:quality.append(0.);continue
            box,area=found
            try:
                xy,error=fit_cube_xy(box,calibrations[name],cube_side_m=self.cube_side_m)
            except (ValueError,np.linalg.LinAlgError):
                quality.append(0.);continue
            valid=error<1.4 and .08<xy[0]<.25 and abs(xy[1])<.12
            quality.append(float(np.exp(-error)) if valid else 0.)
            if valid:observations.append((xy,quality[-1],name))
        self.last_quality=np.asarray(quality);self.last_visible=np.asarray(visible)
        if not locked and observations:
            if len(observations)==2 and np.linalg.norm(observations[0][0]-observations[1][0])>.003:
                observations=[max(observations,key=lambda o:o[1])]
            estimate=sum(xy*weight for xy,weight,_ in observations)/sum(weight for _,weight,_ in observations)
            self.xy=estimate if self.xy is None else .55*self.xy+.45*estimate
        return None if self.xy is None else self.xy.copy()
