"""Residual ACT with causal 100/200ms proprioceptive history, offline/sim only."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from prepare_teacher_dataset import digest, require, reference_rad
from teacher_dataset import checked_file

ROOT=Path(__file__).resolve().parents[2]
CAMERAS=('workspace','wrist')
STATE_DIM=20


def history_state(times, positions, now=None):
    """No samples newer than now. Velocities use actual elapsed seconds."""
    times=np.asarray(times,dtype=np.float64);positions=np.asarray(positions,dtype=np.float64)
    require(len(times)>0 and positions.shape==(len(times),6),'历史维度异常')
    now=float(times[-1] if now is None else now)
    known=times<=now+1e-10;times=times[known];positions=positions[known]
    require(len(times)>0 and np.all(np.diff(times)>0),'历史为空或非递增')
    current=positions[-1];velocities=[];availability=[]
    for lag in (.1,.2):
        at=max(times[0],times[-1]-lag);dt=times[-1]-at
        previous=np.array([np.interp(at,times,positions[:,j]) for j in range(6)])
        velocities.extend((current-previous)/dt if dt>1e-6 else np.zeros(6))
        availability.append(min(dt/lag,1.))
    return np.r_[current,velocities,availability].astype(np.float32)


def prepare_real(source, native_root, output):
    source=Path(source).resolve();native_root=Path(native_root).resolve();output=Path(output).resolve()
    require(not output.exists(),'历史数据输出已存在')
    manifest=json.loads((source/'dataset.json').read_text());adapt=json.loads((native_root/'adaptation.json').read_text())
    require(digest(source/'dataset.json')==adapt['source_dataset_sha256'],'原生数据来源不匹配')
    robot=json.loads(checked_file(source,'robot_snapshot.json',manifest['artifacts']['robot_snapshot.json']))
    raw=(source/manifest['source_root_relative']).resolve();cache={};arrays={};summaries={}
    for split in ('train','validation'):
        rows=[json.loads(v) for v in checked_file(source,split+'.jsonl',manifest['artifacts'][split+'.jsonl']).decode().splitlines()]
        mapping=[json.loads(v) for v in checked_file(native_root,split+'_source_index.jsonl',adapt['artifacts'][split+'_source_index.jsonl']).decode().splitlines()]
        require(len(rows)==len(mapping),'原生行数不一致')
        features=[];targets=[]
        for row,index in zip(rows,mapping):
            ep=row['episode_id'];require(ep==index['source_episode_id'] and row['anchor_ns']==index['anchor_ns'],'原生行来源错位')
            if ep not in cache:
                rr=[json.loads(v) for v in checked_file(raw/ep,'frames.jsonl',manifest['source_fingerprints'][ep]['frames.jsonl']).decode().splitlines()]
                t=np.array([r['timing']['teacher_read_end_ns'] for r in rr],dtype=np.int64)
                pos=reference_rad([r['observation']['state'] for r in rr],robot)
                cache[ep]=(t,pos)
            t,pos=cache[ep];i=row['source_frame_index']
            f=history_state((t[:i+1]-t[0])/1e9,pos[:i+1])
            np.testing.assert_allclose(f[:6],row['observation']['reference_state_rad'],atol=1e-7)
            features.append(f);targets.append(row['future_reference_rad'])
        features=np.asarray(features,dtype=np.float32);targets=np.asarray(targets,dtype=np.float32)
        arrays[split]={'state':features,'target_reference':targets}
        summaries[split]={'windows':len(rows),'episodes':len({r['episode_id'] for r in rows})}
    state=arrays['train']['state'];delta=arrays['train']['target_reference']-state[:,None,:6]
    stats={'state_mean':state.mean(0).tolist(),
           'state_std':np.maximum(state.std(0),[.01]*6+[.05]*12+[.1]*2).tolist(),
           'delta_scale':np.maximum(np.sqrt((delta**2).mean((0,1))),.05).tolist(),
           'delta_mean':[0.]*6,'computed_from':'train_only','state_features':'q6, velocity100ms6, velocity200ms6, history_available2'}
    output.mkdir(parents=True)
    for split,data in arrays.items():np.savez_compressed(output/(split+'.npz'),**data)
    metadata={'schema_version':1,'kind':'real_teacher_history_residual','source':str(source),'native_root':str(native_root),
              'source_sha256':digest(source/'dataset.json'),'native_sha256':digest(native_root/'adaptation.json'),
              'splits':summaries,'normalization':stats,'robot_snapshot':robot,'horizon':16,'image_size_hw':[192,256],
              'history_lags_s':[.1,.2],'future_offsets_s':manifest['future_offsets_s'],
              'action_semantics':'derived_teacher_future_reference_not_sent_commands','deployment_ready':False,
              'artifacts':{split+'.npz':digest(output/(split+'.npz')) for split in arrays}}
    (output/'dataset.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    return metadata


class RealDataset:
    def __init__(self,root,split):
        from lerobot_teacher_adapter import ExplicitFutureACTDataset
        self.root=Path(root);self.manifest=json.loads((self.root/'dataset.json').read_text())
        require(split in ('train','validation'),'只允许训练/验证')
        self.data=np.load(self.root/(split+'.npz'),allow_pickle=False)
        require(digest(self.root/(split+'.npz'))==self.manifest['artifacts'][split+'.npz'],'历史数组改变')
        native=Path(self.manifest['native_root'])
        require(digest(native/'adaptation.json')==self.manifest['native_sha256'],'原生数据清单改变')
        adaptation=json.loads((native/'adaptation.json').read_text())
        for name,sha in adaptation['artifacts'].items():
            if name.startswith(split+'/'):checked_file(native,name,sha)
        self.native=ExplicitFutureACTDataset(native,split,verify=False)
        require(len(self.native)==len(self.data['state']),'历史数据长度不符')
    def __len__(self):return len(self.native)
    def __getitem__(self,i):
        row=self.native[int(i)]
        return {'state':self.data['state'][i],'target_reference':self.data['target_reference'][i],
                'valid':np.ones(16,dtype=bool),
                **{c:row['observation.images.'+c] for c in CAMERAS}}


class SimDataset:
    def __init__(self,root,split):
        self.root=Path(root);self.manifest=json.loads((self.root/'dataset.json').read_text())
        require(split in ('train','validation'),'只允许训练/验证')
        self.episodes=[];self.indices=[]
        for name in self.manifest['splits'][split]:
            path=self.root/name;require(digest(path)==self.manifest['artifacts'][name],'仿真示教改变')
            with np.load(path,allow_pickle=False) as archive:episode={k:archive[k] for k in archive.files}
            ei=len(self.episodes);self.episodes.append(episode)
            self.indices.extend((ei,i) for i in range(len(episode['state'])))
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        ei,t=self.indices[int(index)];e=self.episodes[ei];n=len(e['state'])
        future=np.minimum(np.arange(t,t+16),n-1)
        valid=np.arange(t,t+16)<n
        if bool(e.get('first_only',False)):valid[1:]=False
        return {'state':e['state'][t],'target_reference':e['commands'][future],
                'valid':valid,
                **{c:np.ascontiguousarray(e[c][t].transpose(2,0,1),dtype=np.float32)/255 for c in CAMERAS}}


def load_dataset(root,split):
    m=json.loads((Path(root)/'dataset.json').read_text())
    return (RealDataset if m['kind']=='real_teacher_history_residual' else SimDataset)(root,split)


def build_policy(stats, *, old_checkpoint=None, history_checkpoint=None, device='cpu', image_size=(192,256)):
    import torch
    from lerobot.configs import FeatureType,PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from safetensors.torch import load_file
    config=ACTConfig(device=device,chunk_size=16,n_action_steps=1,use_vae=False,
        pretrained_backbone_weights=None,
        input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(STATE_DIM,)),
                        **{'observation.images.'+c:PolicyFeature(type=FeatureType.VISUAL,shape=(3,*image_size)) for c in CAMERAS}},
        output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(6,))})
    policy=ACTPolicy(config)
    if history_checkpoint:
        policy.load_state_dict(load_file(Path(history_checkpoint)/'model.safetensors',device='cpu'),strict=True)
    elif old_checkpoint:
        original=load_file(Path(old_checkpoint)/'model.safetensors',device='cpu');own=policy.state_dict()
        for name,value in own.items():
            if name in original and value.shape==original[name].shape:own[name]=original[name]
        state_key='model.encoder_robot_state_input_proj.weight'
        own[state_key]=torch.zeros_like(own[state_key]);own[state_key][:,:6]=original[state_key]
        # The former absolute-position head is incompatible with residual labels.
        own['model.action_head.weight']=torch.zeros_like(own['model.action_head.weight'])
        own['model.action_head.bias']=torch.zeros_like(own['model.action_head.bias'])
        policy.load_state_dict(own,strict=True)
    return policy.to(device)


def batch(rows,stats,device):
    import torch
    state=torch.as_tensor(np.stack([r['state'] for r in rows]),dtype=torch.float32,device=device)
    mean=torch.tensor(stats['state_mean'],device=device);std=torch.tensor(stats['state_std'],device=device)
    inputs={'observation.state':(state-mean)/std}
    im_mean=torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
    im_std=torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
    for camera in CAMERAS:
        images=torch.stack([torch.as_tensor(r[camera]) for r in rows]).to(device=device,dtype=torch.float32)
        require(images.ndim==4 and images.shape[1]==3 and float(images.max())<=1.001,'图像需RGB CHW [0,1]')
        inputs['observation.images.'+camera]=(images-im_mean)/im_std
    if 'target_reference' not in rows[0]:return inputs,state[:,:6],None,None
    target=torch.as_tensor(np.stack([r['target_reference'] for r in rows]),dtype=torch.float32,device=device)
    valid=torch.as_tensor(np.stack([r['valid'] for r in rows]),dtype=torch.bool,device=device)
    return inputs,state[:,:6],target,valid


def forward_delta(policy,inputs):
    b=dict(inputs);b['observation.images']=[inputs['observation.images.'+c] for c in CAMERAS]
    return policy.model(b)[0]


def residual_loss(prediction,current,target,valid,scale,first_weight=8.):
    import torch
    desired=(target-current[:,None])/scale
    w=torch.ones(prediction.shape[1],device=prediction.device);w[:4]=2;w[0]=first_weight
    weights=valid[:,:,None]*w[None,:,None]
    per_sample=(torch.abs(prediction-desired)*weights).sum((1,2))/(weights.sum((1,2))*6).clamp_min(1)
    # One causal observation has equal weight whether its correction supervises
    # one action or its original expert rollout supplies a complete chunk.
    position=per_sample.mean()
    transition_valid=(valid[:,1:]&valid[:,:-1])[:,:,None]
    slope=(torch.abs(torch.diff(prediction,dim=1)-torch.diff(desired,dim=1))*transition_valid).sum()/(transition_valid.sum()*6).clamp_min(1)
    return position+.2*slope,{'weighted_l1':float(position.detach().cpu()),'slope_l1':float(slope.detach().cpu())}


def infer(policy,rows,stats,device):
    import torch
    policy.eval()
    with torch.inference_mode():
        inputs,q,_,_=batch(rows,stats,device)
        scale=torch.tensor(stats['delta_scale'],device=device)
        delta=forward_delta(policy,inputs)
        return (q[:,None]+delta*scale).cpu().numpy()


def restore(checkpoint,device='cpu'):
    checkpoint=Path(checkpoint);meta=json.loads((checkpoint/'history_policy.json').read_text())
    require(meta['deployment_ready'] is False and meta['state_dim']==STATE_DIM,'策略格式异常')
    require(meta['action_semantics']=='residual_delta_rad_added_to_current_q' and meta['use_vae'] is False,'残差/历史策略语义不符')
    require(digest(checkpoint/'model.safetensors')==meta['weights_sha256'],'权重改变')
    return build_policy(meta['normalization'],history_checkpoint=checkpoint,device=device,image_size=tuple(meta['image_size_hw'])),meta


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare_real(ROOT/'datasets/teacher_bc_v3',ROOT/'datasets/teacher_lerobot_v1',a.output)['splits'],indent=2))
