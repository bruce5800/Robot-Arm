#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np

from goal_act import make_policy,inputs,arrays
from train_act import atomic_json
from prepare_teacher_dataset import require,digest
from lerobot_teacher_adapter import offline_cache


def run(args):
    import torch
    import torch.nn.functional as F
    offline_cache();torch.set_num_threads(4);torch.manual_seed(20261212)
    require(args.device!='mps' or torch.backends.mps.is_available(),'MPS不可用')
    require(not args.output.exists(),'输出已存在')
    train,m=arrays(args.dataset,'train',geometry_only=args.geometry_only);validation,_=arrays(args.dataset,'validation',geometry_only=args.geometry_only);stats=m['normalization']
    require(not args.geometry_only or args.init is None,'几何16维版本需独立训练，不从36维权重直接初始化')
    p=make_policy(args.device,args.init,state_dim=len(stats['state_mean']));optimizer=torch.optim.AdamW(p.parameters(),lr=args.lr,weight_decay=1e-4)
    def tensors(data):return {k:torch.as_tensor(v,device=args.device,dtype=torch.long if k=='phase' else torch.float32) for k,v in data.items()}
    tr=tensors(train);va=tensors(validation)
    class_count=np.bincount(train['phase'][:,0],minlength=4);cw=torch.tensor(np.sqrt(class_count.sum()/np.maximum(class_count,1)),device=args.device,dtype=torch.float32);cw/=cw.mean()
    horizon=torch.ones(16,device=args.device);horizon[0]=8
    def loss(data,ix,training):
        b=inputs(data['state'][ix],data['visual'][ix],stats,args.device)
        out=p.model(b)[0];valid=data['valid'][ix];weights=valid*horizon[None]
        ce=F.cross_entropy(out[:,:,2:].reshape(-1,4),data['phase'][ix].reshape(-1),weight=cw,reduction='none').reshape(-1,16)
        reg=F.smooth_l1_loss(out[:,:,:2],data['offset'][ix],reduction='none').mean(-1)
        row=(weights*(ce+.5*reg)).sum(1)/weights.sum(1).clamp_min(1)
        transition=1+3*data['transition'][ix]
        total=(row*transition).sum()/transition.sum()
        return total,out
    args.output.mkdir(parents=True);best=None;history=[];started=time.monotonic()
    atomic_json(args.output/'run_config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    for epoch in range(1,args.epochs+1):
        p.train();order=np.random.default_rng(20261212+epoch).permutation(len(train['state']));total=0
        for start in range(0,len(order),args.batch):
            ix=torch.tensor(order[start:start+args.batch],device=args.device)
            optimizer.zero_grad(set_to_none=True);l,_=loss(tr,ix,True);require(bool(torch.isfinite(l)),'loss非有限')
            l.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),1.);optimizer.step();total+=float(l.detach().cpu())
        p.eval();vl=[];pred=[]
        with torch.inference_mode():
            for start in range(0,len(validation['state']),256):
                ix=torch.arange(start,min(start+256,len(validation['state'])),device=args.device);l,out=loss(va,ix,False)
                vl.append((float(l.cpu()),len(ix)));pred.append(out[:,0].cpu().numpy())
        pred=np.concatenate(pred);v=sum(a*n for a,n in vl)/sum(n for _,n in vl)
        metrics={'epoch':epoch,'validation_loss':v,'first_phase_accuracy':float((pred[:,2:].argmax(1)==validation['phase'][:,0]).mean()),
                 'first_offset_mae_mm':float(np.abs(pred[:,:2]-validation['offset'][:,0]).mean()*stats['offset_scale_m']*1000),
                 'elapsed_s':time.monotonic()-started}
        history.append(metrics);atomic_json(args.output/'history.json',history);atomic_json(args.output/'progress.json',metrics)
        if best is None or v<best['validation_loss']:
            checkpoint=args.output/f'epoch_{epoch:03d}';p.save_pretrained(checkpoint)
            marker={'kind':'calibrated_visual_goal_ACT','normalization':stats,'weights_sha256':digest(checkpoint/'model.safetensors'),
                'deployment_ready':False,'scene_sha256':m['scene_sha256'],'dataset':str(args.dataset.resolve()),'metrics':metrics,
                'action':'four learned stage logits plus camera-relative XY correction; fixed downward IK execution',
                'uses_ground_truth_object_pose':False,'has_raw_image_backbone':False,'perception':'calibrated RGB red-cube geometry'}
            marker['state_features']='measured_geometry16' if args.geometry_only else 'joint_history20_plus_geometry16'
            marker['uses_joint_state_as_policy_input']=not args.geometry_only
            atomic_json(checkpoint/'goal_policy.json',marker);best={'checkpoint':str(checkpoint.resolve()),**metrics};atomic_json(args.output/'best.json',best)
        if epoch%5==0 or epoch==1:print(json.dumps(metrics),flush=True)
    atomic_json(args.output/'result.json',{'completed':True,'best':best,'epochs':args.epochs,'elapsed_s':time.monotonic()-started})
    for name in ('goal_act.py','train_goal_act.py'):shutil.copyfile(Path(__file__).with_name(name),args.output/name)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--batch',type=int,default=128);p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--device',choices=['mps','cpu'],default='mps');p.add_argument('--init',type=Path)
    p.add_argument('--geometry-only',action='store_true')
    run(p.parse_args())
