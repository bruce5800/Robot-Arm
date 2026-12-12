#!/usr/bin/env python3
"""Synthetic hierarchical BC: RGB-estimated targets in, oracle actions as labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from grasp_env import GraspEnv,ROOT,DT
from goal_controller import GoalSensors,GoalExpert,execute_goal
sys.path.insert(0,str(ROOT/'scripts/training'))
from train_act import atomic_json
from prepare_teacher_dataset import digest,require


def run(args):
    require(not args.output.exists(),'拒绝覆盖数据')
    args.output.mkdir(parents=True);env=GraspEnv(render=True,image_size=(384,512))
    manifest={'schema_version':2,'kind':'calibrated_visual_goal_bc','state_dim':36,'visual_dim':10,
        'splits':{'train':[],'validation':[]},'episodes':[],'artifacts':{},'horizon':16,
        'workspace_xy_m':[[.138,.172],[-.018,.018]],'image_size_hw':[384,512],
        'expert_has_ground_truth':True,'policy_inputs_have_ground_truth':False,
        'perception':'red cube RGB bounding boxes + known size/table/camera calibration; no object pose access',
        'action':'learned four-stage choice and XY correction, executed by fixed-downward IK',
        'hardware_accessed':False,'deployment_ready':False}
    from PIL import Image
    try:
        for split,n,base in [('train',args.train,20000),('validation',args.validation,30000)]:
            for i in range(n):
                seed=base+i;rng=np.random.default_rng(seed+1841);xy=rng.uniform([.138,-.018],[.172,.018])
                obs=env.reset(seed,xy);s=GoalSensors();teacher=GoalExpert();states=[];visual=[];goals=[];phases=[];bases=[];errors=[]
                for k in range(180):
                    packet=s.observe(obs,env.camera_calibration(),env.anchor,env.data.site_xmat[env.site_id].reshape(3,3),env.clock)
                    require(packet['valid'],'复位后未看到物块，不能用真值替代')
                    phase,goal,grip=teacher.decide(env,s)
                    states.append(packet['state']);visual.append(packet['visual']);bases.append(packet['base_xy'])
                    goals.append(goal);phases.append(phase)
                    if s.locked_xy is None:errors.append(float(np.linalg.norm(s.tracker.xy-env.cube_position[:2])))
                    command,ik_error=execute_goal(env,goal,grip);s.commit(phase,goal,DT)
                    obs,metrics=env.step(command)
                    if env.hold>=1.8:break
                record={'seed':seed,'split':split,'initial_xy':xy.tolist(),'frames':len(states),
                        'max_open_perception_error_mm':max(errors)*1000 if errors else None,**metrics}
                manifest['episodes'].append(record)
                if metrics['success']:
                    name=f'{split}_{seed}.npz'
                    np.savez_compressed(args.output/name,state=np.asarray(states),visual=np.asarray(visual),
                                        goals=np.asarray(goals),phase=np.asarray(phases,dtype=np.int64),base_xy=np.asarray(bases))
                    manifest['splits'][split].append(name);manifest['artifacts'][name]=digest(args.output/name)
                if i<2:
                    Image.fromarray(obs['workspace']).save(args.output/f'{split}_{seed}_workspace.png')
                    Image.fromarray(obs['wrist']).save(args.output/f'{split}_{seed}_wrist.png')
                atomic_json(args.output/'progress.json',manifest);print(json.dumps(record),flush=True)
        require(all(manifest['splits'].values()),'无有效示教')
        (args.output/'scene.xml').write_text(env.xml);manifest['scene_sha256']=digest(args.output/'scene.xml')
        state=[];visual=[]
        for name in manifest['splits']['train']:
            a=np.load(args.output/name);state.append(a['state']);visual.append(a['visual'])
        state=np.concatenate(state);visual=np.concatenate(visual)
        state_floor=np.array([.01]*6+[.05]*12+[.1]*2+[.005]*3+[.02]*3+[.005]*3+[.1]*4+[.05]+[.005]*2)
        assert len(state_floor)==36
        manifest['normalization']={'state_mean':state.mean(0).tolist(),'state_std':np.maximum(state.std(0),state_floor).tolist(),
            'visual_mean':visual.mean(0).tolist(),'visual_std':np.maximum(visual.std(0),[.005]*6+[.1]*4).tolist(),
            'offset_scale_m':.005,'computed_from':'train_only'}
        atomic_json(args.output/'dataset.json',manifest)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train',type=int,default=80);p.add_argument('--validation',type=int,default=16)
    run(p.parse_args())
