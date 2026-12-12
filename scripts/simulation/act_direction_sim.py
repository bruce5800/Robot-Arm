#!/usr/bin/env python3
"""MuJoCo direction probes and recorded-observation ACT forecast replay.

No camera, serial port, robot bridge, task-success claim or training. The MJCF
preserves the repository URDF kinematics. Inertia/servo gains are illustrative.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/training'))
from prepare_teacher_dataset import digest, require
from analyze_act_validation import load_snapshot

TICK_RAD = 2*math.pi/4096


def vec(text, default=(0., 0., 0.)):
    return np.asarray([float(v) for v in text.split()] if text else default, dtype=float)


def rpy_matrix(rpy):
    r,p,y = rpy; cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                     [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])


def axis_rotation(axis, angle):
    axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
    x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+math.sin(angle)*K+(1-math.cos(angle))*(K@K)


def parse_urdf(path, names):
    root=ET.parse(path).getroot();joints={}
    for j in root.findall('joint'):
        origin=j.find('origin');lim=j.find('limit')
        joints[j.attrib['name']]={'name':j.attrib['name'],'parent':j.find('parent').attrib['link'],
            'child':j.find('child').attrib['link'],'xyz':vec(origin.get('xyz') if origin is not None else None),
            'rpy':vec(origin.get('rpy') if origin is not None else None),
            'axis':vec(j.find('axis').get('xyz')),'range':vec(f'{lim.get("lower")} {lim.get("upper")}')}
    require(set(names)==set(joints),'URDF活动关节与六轴名称不匹配')
    ordered=[joints[n] for n in names]
    require(all(ordered[i]['parent']==ordered[i-1]['child'] for i in range(1,6)), 'URDF不是声明的六轴串联链')
    return root,ordered


def reference_to_sim(reference, robot, cfg):
    q=np.asarray(reference,dtype=np.float64)
    require(q.shape[-1]==6 and np.isfinite(q).all(),'参考角维度或数值异常')
    zeros=np.array([j['student_zero'] for j in robot['joints']])
    # direction/scale already applied to the model reference: do not apply twice.
    return (q+(zeros-np.asarray(cfg['encoder_neutral_ticks']))*TICK_RAD)*np.asarray(cfg['urdf_sign'])+np.asarray(cfg['urdf_offset_rad'])


def sim_to_reference(q, robot, cfg):
    zeros=np.array([j['student_zero'] for j in robot['joints']])
    return (np.asarray(q)-np.asarray(cfg['urdf_offset_rad']))/np.asarray(cfg['urdf_sign'])-(zeros-np.asarray(cfg['encoder_neutral_ticks']))*TICK_RAD


def fk_numpy(joints, angles, local_tip=(0,.003,.105)):
    T=np.eye(4);frames={}
    for j,q in zip(joints,angles):
        A=np.eye(4);A[:3,:3]=rpy_matrix(j['rpy']);A[:3,3]=j['xyz']
        R=np.eye(4);R[:3,:3]=axis_rotation(j['axis'],q)
        T=T@A@R;frames[j['child']]=T.copy()
    # Fixed-jaw frame keeps the TCP proxy independent of gripper opening.
    return (frames['wan2']@np.r_[local_tip,1])[:3]


def mesh_tip(path):
    raw=Path(path).read_bytes()
    data=np.frombuffer(raw[84:],dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]))
    vertices=data['v'].reshape(-1,3)
    tip=vertices[vertices[:,2]>vertices[:,2].max()-.008]
    return np.median(tip,axis=0).astype(float)


def build_model(urdf, cfg):
    import mujoco
    root,joints=parse_urdf(urdf,cfg['joint_names'])
    mj=ET.Element('mujoco',model='act_direction_urdf_kinematics')
    ET.SubElement(mj,'compiler',angle='radian',autolimits='true')
    ET.SubElement(mj,'option',timestep='.002',gravity='0 0 0',integrator='implicitfast')
    visual=ET.SubElement(mj,'visual');ET.SubElement(visual,'global',offwidth='960',offheight='640')
    ET.SubElement(visual,'quality',shadowsize='2048')
    asset=ET.SubElement(mj,'asset');world=ET.SubElement(mj,'worldbody')
    ET.SubElement(world,'light',pos='0 -1 2',dir='0 0 -1',directional='true')
    # Below the entire nominal reach, so reference poses below URDF z=0 remain visible.
    ET.SubElement(world,'geom',name='floor',type='plane',pos='0 0 -.4',size='1 1 .01',rgba='.16 .19 .23 1',contype='0',conaffinity='0')
    bodies={joints[0]['parent']:ET.SubElement(world,'body',name=joints[0]['parent'])}
    for j in joints:
        quat=np.empty(4);mujoco.mju_mat2Quat(quat,rpy_matrix(j['rpy']).reshape(-1))
        body=ET.SubElement(bodies[j['parent']],'body',name=j['child'],pos=' '.join(map(str,j['xyz'])),quat=' '.join(map(str,quat)))
        bodies[j['child']]=body
        ET.SubElement(body,'inertial',mass='.1',pos='0 0 .03',diaginertia='.001 .001 .001')
        ET.SubElement(body,'joint',name=j['name'],type='hinge',axis=' '.join(map(str,j['axis'])),limited='false',damping='1',armature='.01')
    sources={}
    for link in root.findall('link'):
        body=bodies[link.get('name')]
        for index,v in enumerate(link.findall('visual')):
            mesh=v.find('geometry/mesh')
            require(mesh is not None,'只支持当前仓库mesh外观')
            path=(urdf.parent/mesh.get('filename')).resolve()
            require(path.is_relative_to(urdf.parent.resolve()) and path.is_file(),'mesh路径无效')
            name=f'{link.get("name")}_{index}'
            ET.SubElement(asset,'mesh',name=name,file=str(path),scale=mesh.get('scale','1 1 1'))
            ET.SubElement(body,'geom',name=f'visual_{name}',type='mesh',mesh=name,mass='0',rgba='.45 .65 .88 1',contype='0',conaffinity='0',group='2')
            sources[str(path.relative_to(ROOT))]=digest(path)
    fixed_tip=mesh_tip(urdf.parent/'meshes/EEE.stl');moving_tip=mesh_tip(urdf.parent/'meshes/FFF.stl')
    ET.SubElement(bodies['wan2'],'site',name='tcp_proxy',pos='0 .003 .105',size='.004',rgba='.2 1 .4 1')
    for name,body,pos in [('fixed_tip','wan2',fixed_tip),('moving_tip','zhua',moving_tip)]:
        ET.SubElement(bodies[body],'site',name=name,pos=' '.join(map(str,pos)),size='.002',rgba='1 .8 .1 1')
    act=ET.SubElement(mj,'actuator')
    for name in cfg['joint_names']: ET.SubElement(act,'position',name=f'pos_{name}',joint=name,kp='30',kv='3',ctrllimited='false')
    xml=ET.tostring(mj,encoding='unicode')
    model=mujoco.MjModel.from_xml_string(xml)
    return model,joints,xml,sources


def set_pose(model,data,q,cfg):
    import mujoco
    for name,value in zip(cfg['joint_names'],q):
        jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        data.qpos[model.jnt_qposadr[jid]]=value
    mujoco.mj_forward(model,data)


def site(model,data,name):
    import mujoco
    return data.site_xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,name)].copy()


def mapping_probes(model,joints,robot,cfg):
    import mujoco
    data=mujoco.MjData(model)
    rng=np.random.default_rng(20261212);max_error=0.
    lo=np.array([j['student_range'][0] for j in robot['joints']]);hi=np.array([j['student_range'][1] for j in robot['joints']])
    zeros=np.array([j['student_zero'] for j in robot['joints']])
    for _ in range(50):
        ref=(rng.uniform(lo,hi)-zeros)*TICK_RAD;q=reference_to_sim(ref,robot,cfg)
        set_pose(model,data,q,cfg)
        max_error=max(max_error,float(np.max(np.abs(site(model,data,'tcp_proxy')-fk_numpy(joints,q)))))
        require(np.allclose(sim_to_reference(q,robot,cfg),ref,atol=1e-12),'参考/仿真转换不能回环')
    require(max_error<1e-10,'MuJoCo与独立URDF正运动学不一致')
    basis=np.zeros(6);basis[1]=-150*TICK_RAD;basis[5]=200*TICK_RAD
    base=reference_to_sim(basis,robot,cfg);set_pose(model,data,base,cfg)
    base_tip=site(model,data,'tcp_proxy');base_gap=np.linalg.norm(site(model,data,'fixed_tip')-site(model,data,'moving_tip'))
    probes=[]
    for i in range(6):
        positive=basis.copy();positive[i]+=np.deg2rad(5)
        negative=basis.copy();negative[i]-=np.deg2rad(5)
        desired=reference_to_sim(positive,robot,cfg)
        set_pose(model,data,desired,cfg)
        dz=float(site(model,data,'tcp_proxy')[2]-base_tip[2])
        gap=float(np.linalg.norm(site(model,data,'fixed_tip')-site(model,data,'moving_tip'))-base_gap)
        mujoco.mj_resetData(model,data);set_pose(model,data,base,cfg);data.ctrl[:]=base
        data.ctrl[i]=desired[i]
        for _ in range(500):mujoco.mj_step(model,data)
        realized=sim_to_reference(data.qpos,robot,cfg)-basis
        require(realized[i]>0 and abs(realized[i]-np.deg2rad(5))<np.deg2rad(.2),'理想伺服仿真方向/收敛不符')
        probes.append({'id':i+1,'joint':cfg['joint_names'][i],'raw_delta_ticks':5/TICK_RAD*math.pi/180,
                       'command_reference_deg':5.,'realized_reference_deg':float(np.rad2deg(realized[i])),
                       'tcp_proxy_dz_mm_at_plus5deg':dz*1000,'finger_tip_distance_change_mm':gap*1000,
                       'positive_reference':positive.tolist(),'negative_reference':negative.tolist()})
    require(probes[1]['tcp_proxy_dz_mm_at_plus5deg']<0 and probes[2]['tcp_proxy_dz_mm_at_plus5deg']<0,
            '肩/肘增大下压的已知方向与名义映射不一致')
    require(probes[5]['finger_tip_distance_change_mm']>0,'夹爪正向开合几何不符')
    return {'passed':True,'random_fk_samples':50,'max_mujoco_vs_numpy_tcp_error_m':max_error,
            'basis_reference_rad':basis.tolist(),'axis_probes':probes,
            'scope':'simulation mathematical consistency and ideal actuator direction; physical zero/sign calibration remains unverified'}


def policy_statistics(p,y,q,stats,robot,cfg,model):
    import mujoco
    mean=np.array(stats['action']['mean']);std=np.array(stats['action']['std'])
    pred=p*std+mean;truth=y*std+mean
    true_delta=np.rad2deg(truth[:,0]-q);pred_delta=np.rad2deg(pred[:,0]-q)
    moving=np.abs(true_delta)>=1.;opposite=moving & (true_delta*pred_delta<0);same=moving & (true_delta*pred_delta>0)
    per=[]
    for i in range(6):
        count=int(moving[:,i].sum())
        per.append({'id':i+1,'moving_events':count,'same_direction':int(same[:,i].sum()),'opposite_direction':int(opposite[:,i].sum()),
                    'agreement_fraction':float(same[:,i].sum()/count) if count else None})
    data=mujoco.MjData(model);tip_current=[];tip_true=[];tip_pred=[]
    for i in range(len(q)):
        points=[]
        for ref in (q[i],truth[i,0],pred[i,0]):
            set_pose(model,data,reference_to_sim(ref,robot,cfg),cfg);points.append(site(model,data,'tcp_proxy'))
        tip_current.append(points[0]);tip_true.append(points[1]);tip_pred.append(points[2])
    td=np.asarray(tip_true)-np.asarray(tip_current);pd=np.asarray(tip_pred)-np.asarray(tip_current)
    substantial=np.linalg.norm(td,axis=1)>=.002
    opposite_tcp=substantial & (np.sum(td*pd,axis=1)<0)
    horizons=[]
    for k in (0,3,7,15):
        if k >= pred.shape[1]:continue
        td_h=np.rad2deg(truth[:,k]-q);pd_h=np.rad2deg(pred[:,k]-q)
        moving_h=np.abs(td_h)>=1.;opposite_h=moving_h & (td_h*pd_h<0)
        horizons.append({'offset_s':(k+1)*.05,'moving_scalar_events':int(moving_h.sum()),
                         'opposite_direction_events':int(opposite_h.sum()),
                         'opposite_fraction':float(opposite_h.sum()/moving_h.sum()) if moving_h.any() else None})
    return {'predicted_reference_rad':pred,'teacher_future_reference_rad':truth,
            'summary':{'joint_motion_threshold_deg':1.,'moving_scalar_events':int(moving.sum()),
                       'same_direction_events':int(same.sum()),'opposite_direction_events':int(opposite.sum()),
                       'agreement_fraction':float(same.sum()/moving.sum()) if moving.any() else None,'per_joint':per,
                       'horizons':horizons,
                       'tcp_proxy_motion_threshold_mm':2.,'moving_tcp_windows':int(substantial.sum()),
                       'opposite_tcp_dot_product_windows':int(opposite_tcp.sum()),
                       'comparison_scope':'one-step teacher-observation-conditioned forecasts; alternative valid routes may disagree with demonstration'}}


def render_outputs(model,cfg,robot,probes,q,truth,pred,mapping,out):
    import mujoco
    from PIL import Image,ImageDraw,ImageFont
    renderer=mujoco.Renderer(model,height=360,width=480);data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.azimuth=100;camera.elevation=-22
    try: font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
    except OSError:font=ImageFont.load_default()
    visual=np.array([model.geom(i).name.startswith('visual_') for i in range(model.ngeom)])
    def frame(ref,color):
        model.geom_rgba[visual]=color
        set_pose(model,data,reference_to_sim(ref,robot,cfg),cfg)
        renderer.update_scene(data,camera=camera)
        return Image.fromarray(renderer.render().copy())
    def pair(left,right,label_left,label_right,title):
        canvas=Image.new('RGB',(960,430),(24,29,35));canvas.paste(frame(left,[.25,.62,.98,1]),(0,40));canvas.paste(frame(right,[1,.55,.18,1]),(480,40))
        draw=ImageDraw.Draw(canvas);draw.text((12,8),title,font=font,fill=(240,244,248))
        draw.text((12,406),label_left,font=font,fill=(105,190,255));draw.text((492,406),label_right,font=font,fill=(255,175,91))
        return canvas
    error=np.abs(pred-truth).mean(axis=(1,2))
    excursion=np.max(np.abs(truth-q[:,None,:]),axis=(1,2))
    eligible=np.flatnonzero(excursion>np.deg2rad(15))
    good=int(eligible[np.argmin(error[eligible])]);bad=int(np.argmax(error))
    # Fit one shared, fixed camera to both trajectories and all single-axis probes.
    # Fixed framing preserves motion comparisons and prevents a bad forecast
    # disappearing beyond the top of the image.
    poses=[q[good],q[bad],probes['basis_reference_rad']]
    for index in (good,bad):poses.extend(truth[index]);poses.extend(pred[index])
    for item in probes['axis_probes']:poses.extend([item['positive_reference'],item['negative_reference']])
    corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    world_bounds=[]
    for pose in poses:
        set_pose(model,data,reference_to_sim(pose,robot,cfg),cfg)
        for gid in np.flatnonzero(visual):
            local=model.geom_aabb[gid,:3]+corners*model.geom_aabb[gid,3:]
            world_bounds.extend(local@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid])
    bounds=np.asarray(world_bounds);low=bounds.min(axis=0);high=bounds.max(axis=0)
    camera.lookat[:]=(low+high)/2
    radius=np.linalg.norm((high-low)/2)
    camera.distance=float(radius/np.sin(np.deg2rad(model.vis.global_.fovy/2))*1.12)
    (out/'camera.json').write_text(json.dumps({'lookat':camera.lookat.tolist(),'distance':camera.distance,
        'azimuth':camera.azimuth,'elevation':camera.elevation,'geometry_min_m':low.tolist(),'geometry_max_m':high.tolist()},indent=2)+'\n')
    cases=[]
    try:
        for name,index in [('good_forecast',good),('worst_forecast',bad)]:
            frames=[]
            # One frozen observation; show its actual 0.8s forecast, not a closed loop.
            for k in range(len(truth[index])+1):
                t=k*.05
                left=q[index] if k==0 else truth[index,k-1]
                right=q[index] if k==0 else pred[index,k-1]
                frames.append(pair(left,right,'Teacher future reference','ACT forecast',f'{name} | frozen observation -> +{t:.2f}s'))
            frames[-1].save(out/f'{name}.png')
            gif=frames+[frames[-1]]*8+list(reversed(frames))
            gif[0].save(out/f'{name}.gif',save_all=True,append_images=gif[1:],duration=130,loop=0)
            cases.append({'name':name,'validation_index':index,**mapping[index],
                          'mean_error_deg':float(np.rad2deg(error[index])),
                          'snapshot':'frozen input; forward then reverse for inspection, reverse is display-only'})
        frames=[];basis=np.asarray(probes['basis_reference_rad'])
        for item in probes['axis_probes']:
            for amount in np.r_[np.linspace(0,1,5),np.linspace(1,-1,9),np.linspace(-1,0,5)]:
                ref=basis.copy();ref[item['id']-1]+=np.deg2rad(5)*amount
                frames.append(pair(basis,ref,'Baseline pose','Single-axis probe',f'Mapping probe ID {item["id"]} | encoder change {amount*5:+.1f} deg'))
        frames[0].save(out/'axis_probes.gif',save_all=True,append_images=frames[1:],duration=100,loop=0)
    finally:renderer.close()
    return cases


def run(run_path,output,cfg_path,render=True):
    cfg=json.loads(Path(cfg_path).read_text())
    require(cfg['schema_version']==1 and cfg['deployment_ready'] is False and cfg['physical_pose_calibration_verified'] is False,'仿真映射声明异常')
    require(cfg['gravity_for_direction_probe']==[0,0,0] and cfg['contact_enabled'] is False,'本方向检查只支持零重力、无接触场景')
    require(len(cfg['urdf_sign'])==6 and all(x in (-1,1) for x in cfg['urdf_sign']),'仿真符号配置无效')
    s=load_snapshot(run_path);output=Path(output).resolve();require(not output.exists(),'输出已存在，拒绝覆盖')
    urdf=ROOT/cfg['urdf'];model,joints,xml,mesh_hashes=build_model(urdf,cfg)
    robot=s['config']['robot_snapshot'];p,y,q=s['arrays']
    probes=mapping_probes(model,joints,robot,cfg)
    policy=policy_statistics(p,y,q,s['config']['normalization'],robot,cfg,model)
    output.mkdir(parents=True)
    (output/'scene.xml').write_text(xml)
    cases=render_outputs(model,cfg,robot,probes,q,policy['teacher_future_reference_rad'],policy['predicted_reference_rad'],s['mapping'],output) if render else []
    import mujoco
    result={'passed':True,'mujoco_version':mujoco.__version__,'checkpoint_epoch':s['best']['epoch'],
        'checkpoint_sha256':s['marker']['checkpoint_sha256'],'urdf_sha256':digest(urdf),'mesh_sha256':mesh_hashes,
        'configuration':cfg,'urdf_angle_at_model_reference_zero_deg':np.rad2deg(reference_to_sim(np.zeros(6),robot,cfg)).tolist(),
        'mapping_probes':probes,'policy_direction':policy['summary'],'rendered_cases':cases,
        'mode':'recorded_observation_conditioned_forecast_replay',
        'autonomous_closed_loop_tested':False,'grasp_success_rate_measured':False,
        'physical_calibration_verified':False,'dynamics_parameters_calibrated':False,
        'hardware_accessed':False,'input_camera_opened':False,'optimizer_steps':0,'deployment_ready':False,
        'note':'Kinematic direction check plus zero-gravity no-contact illustrative servo probe. Single-axis sim agreement does not verify hardware signs.'}
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(Path(__file__),output/'simulation_source.py')
    lines=['# ACT仿真方向检查', '',
        '使用现有URDF构建MuJoCo场景，先做数学映射与理想伺服方向测试，再回放第25轮模型在已保存观测上的预测。',
        '仿真使用真实记录对应的预测；没有把不同外观的仿真渲染图直接喂给实机视觉策略。不是自主闭环抓取试验，也不计算成功率。', '',
        f'50组随机姿态的独立URDF正运动学与MuJoCo最大差：{probes["max_mujoco_vs_numpy_tcp_error_m"]:.3g}m；六轴+5°理想伺服响应均通过。',
        '按示例编码器中位2048建立名义映射。软件参考零位不等于URDF零角；未读取浏览器localStorage中的人工显示标定，实物绝对姿态/全部轴方向尚未确认。',
        f'模型参考零位对应URDF角度（°）：{result["urdf_angle_at_model_reference_zero_deg"]}。', '',
        '| ID | 同向 / 有明显运动的关节点 | 同向比例 |', '|---|---:|---:|']
    for e in policy['summary']['per_joint']:
        fraction=f'{e["agreement_fraction"]*100:.1f}%' if e['agreement_fraction'] is not None else '无明显运动'
        lines.append(f'| {e["id"]} | {e["same_direction"]}/{e["moving_events"]} | {fraction} |')
    lines += ['', '| 预测时刻 | 反向 / 有明显运动的关节点 | 反向比例 |','|---|---:|---:|']
    for e in policy['summary']['horizons']:
        fraction=f'{e["opposite_fraction"]*100:.1f}%' if e['opposite_fraction'] is not None else '无明显运动'
        lines.append(f'| +{e["offset_s"]:.2f}s | {e["opposite_direction_events"]}/{e["moving_scalar_events"]} | {fraction} |')
    lines += ['', '明显运动定义为教师+50ms参考相对当前变化至少1°。这里只比较示教方向；不同有效路线可能不同向，不能把比例当任务成功率。',
        '肩/肘编码器正向在该测试姿态下使末端参考点下降，与已知“读数增大下压”一致；夹爪正向增大两指尖几何距离。TCP与指尖标记仅用于方向观察，未做实物TCP/开口标定。',
        '回放不按URDF标称±90°钳制，以免隐藏校准范围/模型输出的差异；此设置仅限无接触方向显示，不改变真实限位。', '',
        'GIF包含倒放，倒放仅用于反复观察。动画中输入固定，展示该观测下未来0.8s预测，真实闭环还需要匹配相机、反馈和接触动力学。',
        '本次使用冻结训练快照，不使用当前robot.local.json中的verified状态来宣布仿真或硬件验证通过；未改该配置。']
    if render:
        lines += ['', '| 回放样本 | 来源 | 平均关节误差 |','|---|---|---:|']
        for case in cases:
            lines.append(f'| {case["name"]} | {case["source_episode_id"]} / frame {case["source_frame_index"]} | {case["mean_error_deg"]:.2f}° |')
        for label,name in [('单轴方向','axis_probes'),('较好预测','good_forecast'),('最差预测','worst_forecast')]:
            lines += ['',f'![{label}]({output/(name+".gif")})']
    else:lines += ['', '本次使用--no-render，只生成数值检查，未生成动画。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    for name,sha in s['protected_hashes'].items():require(digest(s['run']/name)==sha,'仿真期间原训练产物改变')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/act_v1_full_30ep_20261211')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/simulation_direction_v1.json')
    parser.add_argument('--no-render',action='store_true')
    args=parser.parse_args()
    r=run(args.run,args.output,args.config,not args.no_render)
    print(json.dumps({k:r[k] for k in ('passed','mapping_probes','policy_direction','rendered_cases')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
