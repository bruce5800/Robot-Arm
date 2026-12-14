"""Offline robot/world/hand-eye geometry. No device access or motion commands.

Returns calibration candidates only. The TCP and load-bearing controller require
separate physical checks. Joint-1/5 zero offsets are gauge-fixed, absorbed into
base/table and wrist/camera transforms respectively.
"""
import xml.etree.ElementTree as ET

import cv2
import numpy as np


def transform(rotation=None,translation=None):
    T=np.eye(4)
    if rotation is not None:T[:3,:3]=rotation
    if translation is not None:T[:3,3]=np.asarray(translation).reshape(3)
    return T


def vector(text):return np.asarray([float(v) for v in text.split()])


def urdf_chain(path):
    root=ET.parse(path).getroot();result=[]
    for i in range(5):
        name='Rotation'+(str(i+1) if i else '')
        joint=root.find(f"joint[@name='{name}']")
        origin=joint.find('origin');r,p,y=vector(origin.attrib.get('rpy','0 0 0'))
        Rx=cv2.Rodrigues(np.array([r,0.,0.]))[0]
        Ry=cv2.Rodrigues(np.array([0.,p,0.]))[0]
        Rz=cv2.Rodrigues(np.array([0.,0.,y]))[0]
        result.append((transform(Rz@Ry@Rx,vector(origin.attrib.get('xyz','0 0 0'))),
                       vector(joint.find('axis').attrib['xyz'])))
    return result


def fk(chain,raw,signs,offsets,geometry=None):
    q=(np.asarray(raw)[:5]-2048)*2*np.pi/4096*np.asarray(signs)+np.asarray(offsets)
    T=np.eye(4)
    for index,((origin,axis),angle) in enumerate(zip(chain,q)):
        if geometry is not None:
            origin=origin.copy()
            if index==1:origin[:3,3]+=np.r_[0.,geometry[:2]]
            if index==2:origin[2,3]+=geometry[2]
            if index==3:origin[2,3]+=geometry[3]
        T=T@origin@transform(cv2.Rodrigues(axis*angle)[0])
    return T


def seed_transforms(base_from_hand,camera_from_table):
    hand_from_base=[np.linalg.inv(T) for T in base_from_hand]
    Rw,tw,Rc,tc=cv2.calibrateRobotWorldHandEye(
        [T[:3,:3].copy() for T in camera_from_table],[T[:3,3:4].copy() for T in camera_from_table],
        [T[:3,:3].copy() for T in hand_from_base],[T[:3,3:4].copy() for T in hand_from_base],
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    return transform(Rw,tw),transform(Rc,tc)


def pack(A,B,offset):
    return np.r_[cv2.Rodrigues(A[:3,:3])[0].reshape(3),A[:3,3],
                 cv2.Rodrigues(B[:3,:3])[0].reshape(3),B[:3,3],offset[1:4]]


def unpack(x):
    return (transform(cv2.Rodrigues(x[:3])[0],x[3:6]),
            transform(cv2.Rodrigues(x[6:9])[0],x[9:12]),np.r_[0.,x[12:15],0.])


def rotation_log(R):
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])*.5
    s=np.linalg.norm(v);c=np.clip((np.trace(R)-1)*.5,-1,1)
    if s<1e-8:
        return v if c>0 else cv2.Rodrigues(R)[0].reshape(3)
    return v*(np.arctan2(s,c)/s)


def residual(x,chain,raw,camera_from_table,signs):
    table_from_base,camera_from_hand,offset=unpack(x)
    base_from_table=np.linalg.inv(table_from_base)
    values=[]
    for q,observed in zip(raw,camera_from_table):
        predicted=camera_from_hand@np.linalg.inv(fk(chain,q,signs,offset,x[15:] if len(x)>15 else None))@base_from_table
        values.extend((predicted[:3,3]-observed[:3,3])/.003)
        values.extend(rotation_log(predicted[:3,:3]@observed[:3,:3].T)/np.deg2rad(1.))
    return np.asarray(values)


def optimize(x,chain,raw,observed,signs,*,offset_limit=.35):
    damping=.01
    for _ in range(70):
        error=residual(x,chain,raw,observed,signs)
        J=np.column_stack([(residual(x+np.eye(len(x))[j]*1e-5,chain,raw,observed,signs)-error)/1e-5 for j in range(len(x))])
        # Huber weights protect against isolated PnP outliers without deleting evidence.
        weights=1/np.maximum(1,np.abs(error)/2.)
        step=np.linalg.solve(J.T@(weights[:,None]*J)+damping*np.eye(len(x)),-J.T@(weights*error))
        candidate=x+step;candidate[12:15]=np.clip(candidate[12:15],-offset_limit,offset_limit)
        if len(x)>15:candidate[15:]=np.clip(candidate[15:],-.03,.03)
        new=residual(candidate,chain,raw,observed,signs)
        loss=lambda e:np.sum(np.where(np.abs(e)<=2,e*e,4*np.abs(e)-4))
        if loss(new)<loss(error):
            x=candidate;damping=max(1e-6,damping*.3)
            if np.linalg.norm(step)<1e-7:break
        else:damping=min(1e6,damping*10)
    return x


def pose_errors(x,chain,raw,observed,signs):
    e=residual(x,chain,raw,observed,signs).reshape(-1,6)
    return np.linalg.norm(e[:,:3],axis=1)*3.,np.linalg.norm(e[:,3:],axis=1)


def fit_robot_eye(chain,raw,observed,*,sign_candidates=None,fit_geometry=False,heldout_mask=None):
    raw=np.asarray(raw,dtype=float);observed=np.asarray(observed,dtype=float)
    if len(raw)<20 or raw.ndim!=2 or raw.shape[1]!=6 or observed.shape!=(len(raw),4,4):
        raise ValueError('至少20组同步的六轴编码器与相机桌面姿态')
    if not np.isfinite(raw).all() or not np.isfinite(observed).all():raise ValueError('非有限标定数据')
    if not np.allclose(observed[:,3,:],[0,0,0,1],atol=1e-8):raise ValueError('无效的齐次姿态矩阵')
    if not np.allclose(observed[:,:3,:3]@observed[:,:3,:3].transpose(0,2,1),np.eye(3),atol=1e-5):raise ValueError('姿态旋转不正交')
    if np.any(np.linalg.det(observed[:,:3,:3])<.99):raise ValueError('姿态旋转发生镜像')
    # No modulo crossing can be treated as a linear joint angle in this first fit.
    if np.ptp(raw[:,4])>2048:raise ValueError('ID5跨零样本需先独立展开，禁止直接拟合')
    span=np.ptp(raw[:,:5],axis=0)*360/4096
    if np.any(span<15):raise ValueError(f'五个姿态轴变化均需至少15度，当前{span.tolist()}')
    held=np.arange(len(raw))%5==0 if heldout_mask is None else np.asarray(heldout_mask,dtype=bool)
    if held.shape!=(len(raw),) or held.sum()<3 or (~held).sum()<15:raise ValueError('至少15组训练姿态和3组完整保留姿态')
    train=~held
    candidates=sign_candidates or [[s1,1,1,s4,s5] for s1 in (1,-1) for s4 in (1,-1) for s5 in (1,-1)]
    fits=[]
    for signs in candidates:
        try:
            offsets=np.zeros(5)
            A,B=seed_transforms([fk(chain,q,signs,offsets) for q in raw[train]],observed[train])
            initial=pack(A,B,offsets)
            if fit_geometry:initial=np.r_[initial,np.zeros(4)]
            x=optimize(initial,chain,raw[train],observed[train],signs)
            train_t,train_r=pose_errors(x,chain,raw[train],observed[train],signs)
            fits.append((float(np.mean(train_t**2+train_r**2)),x,signs,train_t,train_r))
        except (cv2.error,np.linalg.LinAlgError,ValueError):continue
    if not fits:raise ValueError('手眼求解退化；需更多非共面、不同轴姿态')
    fits.sort(key=lambda v:v[0]);_,x,signs,train_t,train_r=fits[0]
    held_t,held_r=pose_errors(x,chain,raw[held],observed[held],signs)
    A,B,offset=unpack(x)
    error=residual(x,chain,raw[train],observed[train],signs)
    J=np.column_stack([(residual(x+np.eye(len(x))[j]*1e-5,chain,raw[train],observed[train],signs)-error)/1e-5 for j in range(len(x))])
    singular=np.linalg.svd(J,compute_uv=False)
    issues=[]
    if np.max(held_t)>3.:issues.append('保留姿态位置误差超过3mm')
    if np.max(held_r)>1.5:issues.append('保留姿态方向误差超过1.5度')
    if np.max(np.abs(offset))>.34:issues.append('关节零偏贴近搜索边界')
    if singular[-1]/singular[0]<1e-5:issues.append('标定姿态不足以约束全部参数')
    result={'kind':'robot_world_hand_eye_candidate','quality_gate_passed':not issues,
        'quality_gate_issues':issues,'urdf_sign_first5':list(signs),
        'urdf_offset_rad_first5':offset.tolist(),'table_from_base':A.tolist(),
        'camera_from_hand':B.tolist(),'joint_span_deg':span.tolist(),
        'train_translation_mm':train_t.tolist(),'train_rotation_deg':train_r.tolist(),
        'heldout_translation_mm':held_t.tolist(),'heldout_rotation_deg':held_r.tolist(),
        'jacobian_singular_values':singular.tolist(),
        'selection':'axis signs selected on training only; entire held-out poses reserved',
        'gauge':'joint1 and joint5 offsets fixed zero; absorbed by base/table and hand/camera transforms',
        'tcp_calibration_verified':False,'load_holding_verified':False,'deployment_ready':False}
    if fit_geometry:
        result['kinematic_geometry_delta_m']=dict(zip(('shoulder_y','shoulder_z','upper_arm_length','forearm_length'),x[15:].tolist()))
        if np.max(np.abs(x[15:]))>.029:
            result['quality_gate_passed']=False;result['quality_gate_issues'].append('几何修正贴近30mm搜索边界')
    return result
