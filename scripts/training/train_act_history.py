#!/usr/bin/env python3
"""Train history/residual ACT on real or physics-sim demonstrations, no hardware."""
import argparse
import json
from pathlib import Path
import time
import shutil

import numpy as np

from act_history_policy import ROOT,load_dataset,build_policy,batch,forward_delta,residual_loss
from lerobot_teacher_adapter import offline_cache
from prepare_teacher_dataset import digest,require
from train_act import atomic_json


def evaluate(policy,data,stats,device):
    import torch
    from act_history_policy import infer
    predictions=[];targets=[];current=[];masks=[]
    for start in range(0,len(data),16):
        rows=[data[i] for i in range(start,min(start+16,len(data)))]
        predictions.append(infer(policy,rows,stats,device));targets.extend(r['target_reference'] for r in rows)
        current.extend(r['state'][:6] for r in rows);masks.extend(r['valid'] for r in rows)
    p=np.concatenate(predictions);y=np.asarray(targets);q=np.asarray(current);mask=np.asarray(masks)
    error=np.abs(p-y)*180/np.pi;movement=(y[:,0]-q)*180/np.pi;dp=(p[:,0]-q)*180/np.pi
    moving=np.abs(movement)>=1;opposite=moving&(movement*dp<0)
    metrics={'windows':len(p),'mae_deg':float(error[mask].mean()),'first_step_mae_deg':float(error[:,0].mean()),
             'last_step_mae_deg':float(error[:,-1][mask[:,-1]].mean()),
             'hold_first_step_mae_deg':float(np.abs(y[:,0]-q).mean()*180/np.pi),
             'moving_events':int(moving.sum()),'opposite_events':int(opposite.sum()),
             'opposite_fraction':float(opposite.sum()/moving.sum()) if moving.any() else None,
             'moving_same_direction_fraction':float((moving&(movement*dp>0)).sum()/moving.sum()) if moving.any() else None}
    return metrics,(p,y,q)


def run(args):
    import torch
    offline_cache();torch.set_num_threads(4);torch.manual_seed(args.seed)
    require(args.device!='mps' or torch.backends.mps.is_available(),'MPS不可用，不静默回退')
    require(not args.output.exists(),'不覆盖训练输出')
    train=load_dataset(args.dataset,'train');validation=load_dataset(args.dataset,'validation')
    manifest=train.manifest;stats=manifest['normalization']
    if args.init_history:
        stats=json.loads((args.init_history/'history_policy.json').read_text())['normalization']
    policy=build_policy(stats,old_checkpoint=args.init_old,history_checkpoint=args.init_history,
                        device=args.device,image_size=tuple(manifest['image_size_hw']))
    if args.freeze_backbone:
        for name,p in policy.named_parameters():
            if name.startswith('model.backbone'):
                p.requires_grad_(args.unfreeze_layer4 and '.layer4.' in name)
    optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-4)
    args.output.mkdir(parents=True)
    provenance=args.output/'provenance';provenance.mkdir()
    for filename in ('act_history_policy.py','train_act_history.py'):
        shutil.copyfile(Path(__file__).with_name(filename),provenance/filename)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg.update(normalization=stats,dataset_sha256=digest(args.dataset/'dataset.json'),
               train_windows=len(train),validation_windows=len(validation),state_dim=20,
               source_sha256={name:digest(provenance/name) for name in ('act_history_policy.py','train_act_history.py')},
               action_semantics='q_current_plus_predicted_delta_rad',use_vae=False,hardware_accessed=False,deployment_ready=False)
    atomic_json(args.output/'run_config.json',cfg)
    scale=torch.tensor(stats['delta_scale'],device=args.device);history=[];best=None;step=0;started=time.monotonic()
    for epoch in range(1,args.epochs+1):
        policy.train();order=np.random.default_rng(args.seed+epoch).permutation(len(train));total=0.;seen=0
        for start in range(0,len(order),args.batch):
            rows=[train[int(i)] for i in order[start:start+args.batch]]
            inputs,q,target,valid=batch(rows,stats,args.device)
            optimizer.zero_grad(set_to_none=True);prediction=forward_delta(policy,inputs)
            loss,_=residual_loss(prediction,q,target,valid,scale,args.first_weight)
            require(bool(torch.isfinite(loss)),'loss非有限')
            loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.);optimizer.step()
            total+=float(loss.detach().cpu())*len(rows);seen+=len(rows);step+=1
            if step%100==0 or start==0:
                atomic_json(args.output/'progress.json',{'epoch':epoch,'rows':seen,'total_rows':len(train),'step':step,
                    'loss':float(loss.detach().cpu()),'elapsed_s':time.monotonic()-started,'best':best,'status':'training'})
                print(f'epoch{epoch} rows{seen}/{len(train)} step{step} loss{float(loss.detach().cpu()):.5f}',flush=True)
        metrics,arrays=evaluate(policy,validation,stats,args.device)
        entry={'epoch':epoch,'loss':total/seen,'validation':metrics,'elapsed_s':time.monotonic()-started}
        history.append(entry);atomic_json(args.output/'history.json',history)
        # Prioritize near-term control while retaining the full chunk objective.
        score=metrics['first_step_mae_deg']+.15*metrics['mae_deg']
        if best is None or score<best['score']:
            ckpt=args.output/f'epoch_{epoch:03d}';policy.save_pretrained(ckpt)
            marker={'schema_version':1,'state_dim':20,'normalization':stats,'image_size_hw':manifest['image_size_hw'],
                    'action_semantics':'residual_delta_rad_added_to_current_q','use_vae':False,'epoch':epoch,
                    'validation':metrics,'weights_sha256':digest(ckpt/'model.safetensors'),
                    'hardware_accessed':False,'deployment_ready':False,'source_kind':manifest['kind']}
            atomic_json(ckpt/'history_policy.json',marker)
            best={'epoch':epoch,'checkpoint':str(ckpt.resolve()),'score':score,'validation':metrics}
            atomic_json(args.output/'best.json',best)
            np.savez_compressed(args.output/'best_validation_predictions.npz',prediction=arrays[0],target=arrays[1],current=arrays[2])
        print(json.dumps(entry,ensure_ascii=False),flush=True)
    atomic_json(args.output/'result.json',{'completed':True,'epochs':args.epochs,'best':best,'elapsed_s':time.monotonic()-started,
                                         'hardware_accessed':False,'deployment_ready':False})
    atomic_json(args.output/'progress.json',{'status':'complete','best':best,'step':step})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init-old',type=Path);p.add_argument('--init-history',type=Path)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--device',choices=['mps','cpu'],default='mps')
    p.add_argument('--seed',type=int,default=20261212);p.add_argument('--first-weight',type=float,default=8.)
    p.add_argument('--freeze-backbone',action='store_true')
    p.add_argument('--unfreeze-layer4',action='store_true')
    run(p.parse_args())
