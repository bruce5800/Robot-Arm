#!/usr/bin/env python3
"""Policy-only closed-loop grasp evaluation. Cube ground truth is metrics only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import shutil
import hashlib
from collections import deque

import numpy as np

from grasp_env import GraspEnv,ROOT,DT,OPEN
sys.path.insert(0,str(ROOT/'scripts/training'))
from act_history_policy import restore,infer
from prepare_teacher_dataset import require,digest
from train_act import atomic_json


def run(args):
    import torch
    from PIL import Image,ImageDraw,ImageFont
    torch.set_num_threads(4)
    require(not args.output.exists(),'不覆盖评估目录')
    policy,meta=restore(args.checkpoint,args.device)
    policy.eval();args.output.mkdir(parents=True);env=GraspEnv(render=True,radius=args.radius)
    for filename in ('grasp_env.py','evaluate_grasp_policy.py'):
        shutil.copyfile(Path(__file__).with_name(filename),args.output/filename)
    try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    result={'checkpoint':str(args.checkpoint.resolve()),'weights_sha256':meta['weights_sha256'],
            'policy_inputs':['current_q','causal_100ms_200ms_velocity','history_availability','workspace_RGB','wrist_RGB'],
            'oracle_inputs_to_policy':False,'expert_fallback':False,'object_attachment_constraints':False,
            'controller':'ACT residual history; time-aligned absolute-target ensemble, replan at20Hz',
            'temporal_ensemble_window':args.ensemble_window,
            'success_criterion':'cube lift >35mm, bilateral pad normal force >0.03N, speed<0.03m/s continuously >=1s; still held at end',
            'radius_m':args.radius,'eval_seeds':args.seeds,'episodes':[],
            'hardware_accessed':False,'deployment_ready':False,
            'environment_source_sha256':digest(ROOT/'scripts/simulation/grasp_env.py'),
            'scene_sha256':hashlib.sha256(env.xml.encode()).hexdigest(),
            'mapping_config_sha256':digest(ROOT/'configs/simulation_direction_v1.json'),
            'bench_spec_sha256':digest(ROOT/'configs/grasp_sim_v1.json'),
            'physics_parameters_calibrated':False,'physical_pose_calibration_verified':False,
            'self_contacts_enabled':False,'inference_device':args.device}
    started=time.monotonic()
    try:
        for seed in args.seeds:
            observation=env.reset(seed);frames=[];states=[];commands=[];applied=[];poses=[];velocities=[];forces=[];hold=[]
            initial=env.initial_cube.copy()
            chunks=deque(maxlen=args.ensemble_window)
            for step in range(args.max_steps):
                # Deliberately construct only the permitted sensor input. Cube
                # pose, contacts, expert phase and simulator time are not inputs.
                row={'state':observation['state'],**{c:np.ascontiguousarray(observation[c].transpose(2,0,1),dtype=np.float32)/255 for c in ('workspace','wrist')}}
                require(row['state'].shape==(20,),'策略状态通道异常')
                prediction=infer(policy,[row],meta['normalization'],args.device)[0]
                chunks.append((step,prediction))
                # Ensemble ABSOLUTE references for the same future interval;
                # averaging deltas from different current states would be wrong.
                aligned=[chunk[step-origin] for origin,chunk in chunks if step-origin<len(chunk)]
                target=np.mean(aligned,axis=0)
                states.append(observation['state']);commands.append(target)
                observation,metrics=env.step(target)
                from act_direction_sim import sim_to_reference
                applied.append(sim_to_reference(env.data.ctrl,env.robot,env.mapping))
                poses.append(env.cube_position);velocities.append(env.data.qvel[6:9].copy());forces.append(env.contacts());hold.append(env.hold)
                if step%2==0:
                    canvas=Image.new('RGB',(768,238),(23,29,37))
                    canvas.paste(Image.fromarray(env.overview()),(0,30))
                    for j,c in enumerate(('workspace','wrist')):canvas.paste(Image.fromarray(observation[c]),(256*(j+1),30))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((8,6),f'ACT closed loop | seed {seed} | t={env.clock:.2f}s | lift={metrics["lift_m"]*1000:.0f}mm | bilateral hold={env.hold:.2f}s',font=font,fill='white')
                    draw.text((8,221),'overview',font=font,fill='white');draw.text((264,221),'workspace input',font=font,fill='white');draw.text((520,221),'wrist input',font=font,fill='white')
                    frames.append(canvas)
                if env.hold>=1.5:break
                if np.linalg.norm(env.cube_position[:2]-initial[:2])>.20:break
            episode={'seed':seed,'initial_cube':initial.tolist(),**env.metrics()}
            np.savez_compressed(args.output/f'rollout_{seed}.npz',state=np.asarray(states),command=np.asarray(commands),
                                applied_command_reference=np.asarray(applied),cube=np.asarray(poses),cube_velocity=np.asarray(velocities),
                                time_s=np.arange(1,len(states)+1)*DT,pad_force=np.asarray(forces),hold=np.asarray(hold))
            if frames:
                frames[0].save(args.output/f'rollout_{seed}.gif',save_all=True,append_images=frames[1:]+[frames[-1]]*10,duration=100,loop=0)
                frames[-1].save(args.output/f'rollout_{seed}.png')
            # A post-evaluation release is a physical negative control, not a
            # fallback used to achieve the success criterion.
            if episode['success']:
                for _ in range(35):
                    release=env.data.qpos[:6].copy();release[5]=OPEN
                    from act_direction_sim import sim_to_reference
                    env.step(sim_to_reference(release,env.robot,env.mapping))
                episode['release_negative_control']={'cube_z_m':float(env.cube_position[2]),
                    'drop_from_held_height_m':float(poses[-1][2]-env.cube_position[2]),
                    'bilateral_contacts_released':bool(np.all(env.contacts()<.03))}
            result['episodes'].append(episode)
            result['successes']=sum(e['success'] for e in result['episodes'])
            result['evaluated']=len(result['episodes']);result['elapsed_s']=time.monotonic()-started
            atomic_json(args.output/'result.json',result)
            print(json.dumps(episode),flush=True)
        (args.output/'scene.xml').write_text(env.xml)
        print(json.dumps({'successes':result['successes'],'evaluated':result['evaluated'],'elapsed_s':result['elapsed_s']}),flush=True)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(2000,2010)))
    p.add_argument('--max-steps',type=int,default=160);p.add_argument('--radius',type=float,default=.012)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--ensemble-window',type=int,choices=range(1,17),default=1)
    run(p.parse_args())
