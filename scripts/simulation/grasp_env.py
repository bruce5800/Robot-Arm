"""URDF-sized MuJoCo bench with a free cube and frictional two-finger grasp.

Physics is synthetic, not calibrated to hardware. No attachment constraints,
object position writes after reset, camera devices, serial or robot bridge.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/training'))
from act_history_policy import history_state
from act_direction_sim import build_model,reference_to_sim,sim_to_reference
from prepare_teacher_dataset import require

DT=.05
OPEN=.55
CLOSE=.10


def camera_axes(position,target):
    z=np.asarray(position)-np.asarray(target);z/=np.linalg.norm(z)
    x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    return ' '.join(map(str,np.r_[x,y]))


def scene_xml(*,cube_side_m=.025):
    require(np.isfinite(cube_side_m) and .005<=cube_side_m<=.1,'物块边长需为5–100mm')
    cfg=json.loads((ROOT/'configs/simulation_direction_v1.json').read_text())
    robot=json.loads((ROOT/'configs/grasp_sim_v1.json').read_text())['robot_snapshot']
    _,_,xml,_=build_model(ROOT/cfg['urdf'],cfg);root=ET.fromstring(xml)
    root.set('model','history_act_friction_grasp')
    root.find('option').set('gravity','0 0 -9.81')
    root.find('option').set('iterations','80');root.find('option').set('cone','elliptic')
    world=root.find('worldbody');floor=world.find("geom[@name='floor']")
    floor.set('pos','0 0 0');floor.set('contype','1');floor.set('conaffinity','6');floor.set('rgba','.23 .29 .34 1')
    for geom in root.findall('.//geom'):
        if geom.get('name','').startswith('visual_'):geom.set('rgba','.18 .45 .69 1')
    low=np.array([j['student_range'][0] for j in robot['joints']]);high=np.array([j['student_range'][1] for j in robot['joints']])
    zero=np.array([j['student_zero'] for j in robot['joints']])
    qlo=reference_to_sim((low-zero)*2*np.pi/4096,robot,cfg)
    qhi=reference_to_sim((high-zero)*2*np.pi/4096,robot,cfg)
    masses=[.08,.12,.10,.06,.05,.02]
    for i,name in enumerate(cfg['joint_names']):
        joint=root.find(f".//joint[@name='{name}']");joint.set('limited','true')
        joint.set('range',f'{qlo[i]} {qhi[i]}');joint.set('damping','.08' if i<5 else '.02');joint.set('armature','.002' if i<5 else '.0002')
        body=next(b for b in root.findall('.//body') if b.find(f"joint[@name='{name}']") is not None)
        inertial=body.find('inertial');inertial.set('mass',str(masses[i]));inertial.set('diaginertia','.00015 .00015 .00015')
    collision={'contype':'2','conaffinity':'5','friction':'1.2 .01 .0001','condim':'4','solref':'.006 1','solimp':'.95 .99 .001'}
    for name,length,radius in [('jian1',.118,.010),('jian2',.118,.010),('wan',.0635,.009)]:
        b=root.find(f".//body[@name='{name}']")
        ET.SubElement(b,'geom',name='collision_'+name,type='capsule',fromto=f'0 0 0 0 0 {length}',size=str(radius),rgba='.3 .4 .5 0',mass='0',**collision)
    fixed=root.find(".//body[@name='wan2']");moving=root.find(".//body[@name='zhua']")
    ET.SubElement(fixed,'geom',name='fixed_pad',type='box',pos='0 .012 .093',size='.008 .003 .008',rgba='.08 .08 .08 1',mass='0',**collision)
    ET.SubElement(moving,'geom',name='moving_pad',type='box',pos='0 .014 .073',size='.008 .003 .008',rgba='.08 .08 .08 1',mass='0',**collision)
    ET.SubElement(fixed,'site',name='grasp_anchor',pos='0 -.0035 .093',size='.002',rgba='0 1 0 .2')
    wrist_pos=[.035,-.045,.055]
    ET.SubElement(fixed,'camera',name='wrist',pos=' '.join(map(str,wrist_pos)),xyaxes=camera_axes(wrist_pos,[0,-.004,.103]),fovy='74')
    for name,pos,target in [('workspace',[.35,-.36,.30],[.15,0,.08]),('overview',[.44,-.43,.31],[.13,0,.085])]:
        ET.SubElement(world,'camera',name=name,pos=' '.join(map(str,pos)),xyaxes=camera_axes(pos,target),fovy='48')
    cube=ET.SubElement(world,'body',name='cube',pos='.155 0 .0125')
    ET.SubElement(cube,'freejoint',name='cube_free')
    ET.SubElement(cube,'geom',name='cube_geom',type='box',size='.0125 .0125 .0125',mass='.020',rgba='.9 .035 .025 1',
                  contype='4',conaffinity='3',friction='1.2 .01 .0001',condim='4',solref='.006 1',solimp='.95 .99 .001')
    if cube_side_m!=.025:
        half=cube_side_m/2
        cube.set('pos',f'.155 0 {half}')
        cube.find('geom').set('size',f'{half} {half} {half}')
    for i,a in enumerate(root.find('actuator')):
        a.set('kp','120' if i<5 else '12');a.set('kv','4' if i<5 else '.12')
        a.set('forcelimited','true');a.set('forcerange','-3 3' if i<5 else '-.35 .35')
    return ET.tostring(root,encoding='unicode'),robot,cfg


class GraspEnv:
    def __init__(self, *, render=False, radius=.012, image_size=(192,256),cube_side_m=.025):
        self.cube_side_m=cube_side_m
        self.xml,self.robot,self.mapping=scene_xml(cube_side_m=cube_side_m)
        self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
        self.ik_data=mujoco.MjData(self.model);self.radius=radius;self.renderer=None
        self.site_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_SITE,'grasp_anchor')
        self.cube_body=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'cube')
        self.cube_geom=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,'cube_geom')
        self.pad_ids=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,n) for n in ('fixed_pad','moving_pad')]
        self.low=self.model.jnt_range[:6,0].copy();self.high=self.model.jnt_range[:6,1].copy()
        self.image_size=tuple(image_size)
        if render:self.renderer=mujoco.Renderer(self.model,height=self.image_size[0],width=self.image_size[1])
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
    @property
    def cube_position(self):return self.data.xpos[self.cube_body].copy()
    @property
    def anchor(self):return self.data.site_xpos[self.site_id].copy()
    @property
    def reference(self):return sim_to_reference(self.data.qpos[:6],self.robot,self.mapping)
    def solve_ik(self,target,initial=None):
        d=self.ik_data;q=np.array([0.,.52,1.4,np.pi-.52-1.4,0.,OPEN]) if initial is None else np.asarray(initial).copy()
        Rtarget=np.diag([-1.,1.,-1.]);jacp=np.zeros((3,self.model.nv));jacr=jacp.copy()
        for _ in range(100):
            d.qpos[:6]=q;mujoco.mj_forward(self.model,d)
            R=d.site_xmat[self.site_id].reshape(3,3)
            er=.5*sum(np.cross(R[:,i],Rtarget[:,i]) for i in range(3))
            ep=np.asarray(target)-d.site_xpos[self.site_id]
            if np.linalg.norm(ep)<.00015 and np.linalg.norm(er)<.003:break
            mujoco.mj_jacSite(self.model,d,jacp,jacr,self.site_id)
            J=np.r_[jacp[:,:5],.06*jacr[:,:5]];e=np.r_[ep,.06*er]
            dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*1e-6,e)
            q[:5]=np.clip(q[:5]+np.clip(dq,-.12,.12),self.low[:5]+.001,self.high[:5]-.001)
        return q,float(np.linalg.norm(ep))
    def reset(self,seed=0,object_xy=None):
        rng=np.random.default_rng(seed);mujoco.mj_resetData(self.model,self.data)
        q,error=self.solve_ik([.155,0,.060]);require(error<.002,'复位IK失败')
        q[:5]+=rng.normal(0,.006,5);q[5]=OPEN
        self.data.qpos[:6]=q;self.data.ctrl[:]=q
        xy=np.array([.155,0])+rng.uniform(-self.radius,self.radius,2)
        if object_xy is not None:
            xy=np.asarray(object_xy,dtype=float)
            require(xy.shape==(2,) and np.isfinite(xy).all(),'物块初始位置异常')
        start_z=.013 if self.cube_side_m==.025 else self.cube_side_m/2+.0005
        self.data.qpos[6:9]=[*xy,start_z];self.data.qpos[9:13]=[1,0,0,0]
        mujoco.mj_forward(self.model,self.data)
        for _ in range(150):mujoco.mj_step(self.model,self.data)
        self.initial_cube=self.cube_position;self.clock=0.;self.times=[0.];self.positions=[self.reference]
        self.hold=0.;self.max_hold=0.;self.max_lift=0.;self.steps=0;self.clip_events=0
        return self.observe()
    def contacts(self):
        forces=np.zeros(2)
        for contact_index in range(self.data.ncon):
            c=self.data.contact[contact_index];pair={int(c.geom1),int(c.geom2)}
            if self.cube_geom not in pair:continue
            for i,pad in enumerate(self.pad_ids):
                if pad in pair:
                    force=np.zeros(6);mujoco.mj_contactForce(self.model,self.data,contact_index,force)
                    forces[i]+=max(0.,force[0])
        return forces
    def observe(self):
        state=history_state(self.times,self.positions)
        result={'state':state}
        if self.renderer is not None:
            for name in ('workspace','wrist'):
                self.renderer.update_scene(self.data,camera=name)
                result[name]=np.ascontiguousarray(self.renderer.render())
        return result
    def step(self,reference):
        desired=reference_to_sim(reference,self.robot,self.mapping)
        limited=np.clip(desired,self.low+.001,self.high-.001)
        self.clip_events+=int(np.max(np.abs(limited-desired))>1e-6)
        rate=np.array([.09]*5+[.075]);self.data.ctrl[:]=self.data.ctrl+np.clip(limited-self.data.ctrl,-rate,rate)
        for _ in range(round(DT/self.model.opt.timestep)):
            mujoco.mj_step(self.model,self.data)
            lift=float(self.cube_position[2]-self.initial_cube[2]);self.max_lift=max(self.max_lift,lift)
            both=np.all(self.contacts()>.03);stable=np.linalg.norm(self.data.qvel[6:9])<.03
            self.hold=self.hold+self.model.opt.timestep if lift>.035 and both and stable else 0.
            self.max_hold=max(self.max_hold,self.hold)
        self.steps+=1;self.clock=self.steps*DT;self.times.append(self.clock);self.positions.append(self.reference)
        require(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all(),'物理发散')
        return self.observe(),self.metrics()
    def metrics(self):
        return {'success':self.hold>=1.,'time_s':self.clock,'cube_position':self.cube_position.tolist(),
                'lift_m':float(self.cube_position[2]-self.initial_cube[2]),'max_lift_m':self.max_lift,
                'cube_speed_m_s':float(np.linalg.norm(self.data.qvel[6:9])),
                'continuous_bilateral_hold_s':self.hold,'max_continuous_bilateral_hold_s':self.max_hold,
                'pad_normal_force_n':self.contacts().tolist(),
                'clipped_command_steps':self.clip_events,'steps':self.steps}
    def overview(self):
        require(self.renderer is not None,'未启用渲染')
        self.renderer.update_scene(self.data,camera='overview');return self.renderer.render().copy()
    def camera_calibration(self):
        """Known synthetic calibration/FK only; no object state is returned."""
        result={}
        for name in ('workspace','wrist'):
            cid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_CAMERA,name)
            result[name]={'position':self.data.cam_xpos[cid].copy(),
                'rotation':self.data.cam_xmat[cid].reshape(3,3).copy(),
                'fovy':float(self.model.cam_fovy[cid]),'size':self.image_size}
        return result


class Expert:
    """Training-data oracle only. Must never be invoked by policy evaluation."""
    def __init__(self,env):
        self.env=env;self.phase='approach';self.phase_time=0.;self.xy=env.cube_position[:2].copy();self.lift_z=.060
    def command(self):
        env=self.env;cube=env.cube_position
        if self.phase in ('approach','descend'):self.xy=cube[:2].copy()
        if self.phase=='approach':target=np.r_[self.xy,.055];grip=OPEN
        elif self.phase=='descend':target=np.r_[self.xy,.0125];grip=OPEN
        elif self.phase=='close':target=np.r_[self.xy,.0125];grip=CLOSE
        else:target=np.r_[self.xy,self.lift_z];grip=CLOSE
        q,error=env.solve_ik(target,env.data.qpos[:6]);q[5]=grip
        self.phase_time+=DT
        distance=np.linalg.norm(env.anchor-target)
        if self.phase=='approach' and distance<.003:self.phase='descend';self.phase_time=0
        elif self.phase=='descend' and distance<.0025:self.phase='close';self.phase_time=0
        elif self.phase=='close' and self.phase_time>.7 and np.all(env.contacts()>.03):self.phase='lift';self.phase_time=0
        elif self.phase=='close' and self.phase_time>1.:
            self.phase='approach';self.phase_time=0.;self.xy=cube[:2].copy()
        elif self.phase=='lift' and self.phase_time>.5 and not np.all(env.contacts()>.03) and cube[2]<.03:
            self.phase='approach';self.phase_time=0.;self.xy=cube[:2].copy()
        return sim_to_reference(q,env.robot,env.mapping)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--radius',type=float,default=.012)
    a=p.parse_args();env=GraspEnv(radius=a.radius);env.reset(a.seed);expert=Expert(env)
    for i in range(200):
        _,m=env.step(expert.command())
        if i%10==0:print(json.dumps({'phase':expert.phase,'anchor':env.anchor.tolist(),**m}),flush=True)
    print(json.dumps(env.metrics(),indent=2));env.close()
