#!/usr/bin/env python3
"""Learned stage ACT + explicit RGB geometry + IK. No oracle or expert fallback."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from grasp_env import GraspEnv,ROOT,DT,OPEN
from goal_controller import GoalSensors,execute_goal
sys.path.insert(0,str(ROOT/'scripts/training'))
from goal_act import restore,predict
from train_act import atomic_json
from prepare_teacher_dataset import require,digest
from act_direction_sim import sim_to_reference


def cases(args):
    if args.cases:return json.loads(args.cases.read_text())
    result=[]
    if args.grid:
        for iy,y in enumerate(np.linspace(-.015,.015,args.grid)):
            for ix,x in enumerate(np.linspace(.14,.17,args.grid)):
                result.append({'name':f'grid_{iy}_{ix}','seed':50000+iy*args.grid+ix,'xy':[float(x),float(y)]})
    for seed in args.seeds:result.append({'name':f'seed_{seed}','seed':seed,'xy':None})
    return result


def run(args):
    import torch
    torch.set_num_threads(4);require(not args.output.exists(),'拒绝覆盖结果')
    policy,meta=restore(args.checkpoint,args.device);policy.eval();args.output.mkdir(parents=True)
    env=GraspEnv(render=True,image_size=(384,512),cube_side_m=args.cube_side_mm/1000);trials=cases(args)
    require(trials,'没有测试位置')
    for name in ('grasp_env.py','goal_controller.py','vision_goal.py','evaluate_goal_act.py'):
        shutil.copyfile(Path(__file__).with_name(name),args.output/name)
    shutil.copyfile(ROOT/'scripts/training/goal_act.py',args.output/'goal_act.py')
    try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    result={'kind':'calibrated_RGB_geometry_plus_learned_stage_ACT_plus_IK','weights_sha256':meta['weights_sha256'],
        'checkpoint':str(args.checkpoint.resolve()),'policy_has_raw_image_backbone':False,'oracle_input':False,'expert_fallback':False,
        'perception_priors':f'known red{args.cube_side_mm:g}mm cube, table plane, synthetic camera calibration','cartesian_step_m':.004,
        'cube_side_mm':args.cube_side_mm,'training_cube_side_mm':25.,
        'robot_model_gravity_feedforward':True,'world_gravity_m_s2':[0,0,-9.81],'cube_mass_kg':.020,'friction':1.2,
        'success_criterion':'lift>35mm, bilateral pad forces>0.03N, speed<0.03m/s continuously>=1s and held at end',
        'scene_sha256':hashlib.sha256(env.xml.encode()).hexdigest(),'hardware_accessed':False,'deployment_ready':False,
        'blank_images':args.blank_images,'constant_phase':args.constant_phase,'planned_cases':trials,'episodes':[]}
    atomic_json(args.output/'protocol.json',result)
    started=time.monotonic()
    try:
        for case in trials:
            obs=env.reset(case['seed'],case['xy']);initial=env.initial_cube.copy();s=GoalSensors(cube_side_m=env.cube_side_m)
            frames=[];records={k:[] for k in ('state','visual','base_xy','phase','offset','goal','command','cube','pad_force','hold','velocity','perceived_xy','eef','ik_error')}
            record_video=not args.no_video and (not args.video_cases or case['name'] in args.video_cases)
            for step in range(args.max_steps):
                if args.blank_images:obs={**obs,'workspace':np.zeros_like(obs['workspace']),'wrist':np.zeros_like(obs['wrist'])}
                packet=s.observe(obs,env.camera_calibration(),env.anchor,env.data.site_xmat[env.site_id].reshape(3,3),env.clock)
                if packet['valid']:
                    phase,offset,logits=predict(policy,packet,meta['normalization'],args.device)
                    if args.constant_phase is not None:phase=args.constant_phase
                    goal,grip=s.action(phase,offset,packet);command,ik_error=execute_goal(env,goal,grip)
                else:
                    phase=0;offset=np.zeros(2);goal=env.anchor.copy();command=env.reference;ik_error=0.
                s.commit(phase,goal,DT)
                records['state'].append(packet['state']);records['visual'].append(packet['visual']);records['base_xy'].append(packet['base_xy'])
                records['phase'].append(phase);records['offset'].append(offset);records['goal'].append(goal);records['command'].append(command)
                records['perceived_xy'].append(s.tracker.xy.copy() if s.tracker.xy is not None else np.full(2,np.nan))
                obs,metrics=env.step(command)
                for key,val in [('cube',env.cube_position),('pad_force',env.contacts()),('hold',env.hold),
                                ('velocity',env.data.qvel[6:9].copy()),('eef',env.anchor),('ik_error',ik_error)]:records[key].append(val)
                if step%2==0 and record_video:
                    image=Image.new('RGB',(768,238),(23,29,37));image.paste(Image.fromarray(env.overview()).resize((256,192)),(0,30))
                    for j,c in enumerate(('workspace','wrist')):image.paste(Image.fromarray(obs[c]).resize((256,192)),(256*(j+1),30))
                    draw=ImageDraw.Draw(image);draw.text((8,6),f'Visual goal ACT | {case["name"]} | stage={phase} | lift={metrics["lift_m"]*1000:.0f}mm | hold={env.hold:.2f}s',font=font,fill='white')
                    draw.text((8,221),'overview',font=font,fill='white');draw.text((264,221),'workspace RGB',font=font,fill='white');draw.text((520,221),'wrist RGB',font=font,fill='white')
                    frames.append(image)
                if env.hold>=1.5:break
                if np.linalg.norm(env.cube_position[:2]-initial[:2])>.20:break
            episode={**case,'initial_cube':initial.tolist(),**env.metrics()}
            np.savez_compressed(args.output/(case['name']+'.npz'),**{k:np.asarray(v) for k,v in records.items()})
            if frames:
                frames[0].save(args.output/(case['name']+'.gif'),save_all=True,append_images=frames[1:]+[frames[-1]]*10,duration=100,loop=0)
                frames[-1].save(args.output/(case['name']+'.png'))
            if episode['success']:
                held_z=float(env.cube_position[2])
                for _ in range(35):
                    q=env.data.qpos[:6].copy();q[5]=OPEN;env.step(sim_to_reference(q,env.robot,env.mapping))
                episode['release_control']={'cube_z_m':float(env.cube_position[2]),'drop_m':held_z-float(env.cube_position[2]),'released':bool(np.all(env.contacts()<.03))}
            result['episodes'].append(episode);result['evaluated']=len(result['episodes']);result['successes']=sum(e['success'] for e in result['episodes'])
            result['elapsed_s']=time.monotonic()-started;atomic_json(args.output/'result.json',result)
            print(json.dumps(episode),flush=True)
        (args.output/'scene.xml').write_text(env.xml)
        print(json.dumps({'successes':result['successes'],'evaluated':result['evaluated'],'elapsed_s':result['elapsed_s']}),flush=True)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--grid',type=int,default=0);p.add_argument('--seeds',type=int,nargs='*',default=[]);p.add_argument('--cases',type=Path)
    p.add_argument('--max-steps',type=int,default=200);p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--blank-images',action='store_true');p.add_argument('--constant-phase',type=int,choices=range(4))
    p.add_argument('--video-cases',nargs='*',default=[])
    p.add_argument('--cube-side-mm',type=float,default=25.)
    p.add_argument('--no-video',action='store_true');run(p.parse_args())
