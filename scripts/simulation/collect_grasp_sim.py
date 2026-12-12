#!/usr/bin/env python3
"""Generate explicitly synthetic expert demonstrations; no hardware data mixed."""
import argparse
import json
from pathlib import Path
import sys
import shutil

import numpy as np

from grasp_env import GraspEnv,Expert,ROOT
sys.path.insert(0,str(ROOT/'scripts/training'))
from act_history_policy import history_state
from prepare_teacher_dataset import digest,require
from train_act import atomic_json


def run(args):
    require(not args.output.exists(),'不覆盖数据集')
    args.output.mkdir(parents=True);env=GraspEnv(render=True,radius=args.radius)
    source=json.loads((ROOT/'datasets/teacher_act_history_v1/dataset.json').read_text())
    manifest={'schema_version':1,'kind':'synthetic_mujoco_expert_commands','splits':{'train':[],'validation':[]},
        'normalization':source['normalization'],'robot_snapshot':env.robot,'horizon':16,'image_size_hw':[192,256],
        'radius_m':args.radius,'control_hz':20,'gravity':[0,0,-9.81],'cube_mass_kg':.020,'friction':1.2,
        'collision_geometry':'URDF visual, primitive link capsules and two finger pads; self contacts disabled',
        'object_attachment_constraints':False,'actions':'expert absolute position targets for next control interval',
        'oracle_used_for_demonstrations':True,'oracle_allowed_at_policy_evaluation':False,
        'hardware_accessed':False,'deployment_ready':False,'episodes':[],'artifacts':{}}
    policy=policy_meta=None
    if args.base:
        original=json.loads((args.base/'dataset.json').read_text())
        for split,names in original['splits'].items():
            for name in names:
                require(digest(args.base/name)==original['artifacts'][name],'基础示教改变')
                shutil.copyfile(args.base/name,args.output/name)
                manifest['splits'][split].append(name);manifest['artifacts'][name]=original['artifacts'][name]
        manifest['episodes'].extend(original['episodes']);manifest['base_dataset_sha256']=digest(args.base/'dataset.json')
    if args.policy:
        import torch
        from act_history_policy import restore,infer
        torch.set_num_threads(4);policy,policy_meta=restore(args.policy,'cpu')
        manifest['correction_policy_sha256']=policy_meta['weights_sha256']
        manifest['augmentation']='DAgger mixed-policy states with oracle corrections; new rows supervise first action only, including failures'
        manifest['expert_probability']=args.expert_probability
    try:
        for split,seeds in [('train',range(args.seed_start,args.seed_start+args.train)),('validation',range(1000,1000+args.validation))]:
            for seed in seeds:
                observation=env.reset(seed);expert=Expert(env);states=[];commands=[];images={c:[] for c in ('workspace','wrist')}
                phases=[]
                rng=np.random.default_rng(seed+8161)
                for step in range(180):
                    command=expert.command();states.append(observation['state']);commands.append(command)
                    phases.append(expert.phase)
                    for c in images:images[c].append(observation[c])
                    executed=command
                    if policy is not None and rng.random()>args.expert_probability:
                        row={'state':observation['state'],**{c:np.ascontiguousarray(observation[c].transpose(2,0,1),dtype=np.float32)/255 for c in images}}
                        executed=infer(policy,[row],policy_meta['normalization'],'cpu')[0,0]
                    observation,metrics=env.step(executed)
                    if env.hold>=2.:break
                record={'split':split,'seed':seed,'frames':len(states),**metrics}
                manifest['episodes'].append(record)
                # Failed expert attempts remain in the log, not silently relabeled.
                if metrics['success'] or policy is not None:
                    name=f'{split}_{seed:05d}.npz'
                    np.savez_compressed(args.output/name,state=np.asarray(states,dtype=np.float32),
                        commands=np.asarray(commands,dtype=np.float32),phase=np.array(phases),
                        first_only=np.array(policy is not None),
                        **{c:np.asarray(v,dtype=np.uint8) for c,v in images.items()})
                    manifest['splits'][split].append(name);manifest['artifacts'][name]=digest(args.output/name)
                atomic_json(args.output/'collection_progress.json',manifest)
                print(json.dumps(record),flush=True)
        require(all(manifest['splits'].values()),'某划分无成功物理示教')
        (args.output/'scene.xml').write_text(env.xml)
        manifest['scene_sha256']=digest(args.output/'scene.xml')
        atomic_json(args.output/'dataset.json',manifest)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train',type=int,default=24);p.add_argument('--validation',type=int,default=6)
    p.add_argument('--radius',type=float,default=.012)
    p.add_argument('--base',type=Path);p.add_argument('--policy',type=Path)
    p.add_argument('--seed-start',type=int,default=0);p.add_argument('--expert-probability',type=float,default=.35)
    run(p.parse_args())
