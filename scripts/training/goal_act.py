"""Lightweight hierarchical ACT conditioned on causal, calibrated RGB features."""
import json
from pathlib import Path
import numpy as np
from prepare_teacher_dataset import require,digest


def make_policy(device='cpu',checkpoint=None,*,state_dim=36):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs import FeatureType,PolicyFeature
    from safetensors.torch import load_file
    if checkpoint:
        cfg=ACTConfig.from_pretrained(checkpoint);cfg.device=device
    else:
        cfg=ACTConfig(device=device,chunk_size=16,n_action_steps=1,use_vae=False,
            dim_model=128,n_heads=4,dim_feedforward=512,n_encoder_layers=2,n_decoder_layers=1,dropout=0.,
            pretrained_backbone_weights=None,
            input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(state_dim,)),
                            'observation.environment_state':PolicyFeature(type=FeatureType.ENV,shape=(10,))},
            output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(6,))})
    p=ACTPolicy(cfg)
    if checkpoint:p.load_state_dict(load_file(Path(checkpoint)/'model.safetensors',device='cpu'),strict=True)
    return p.to(device)


def inputs(state,visual,stats,device):
    import torch
    s=torch.as_tensor(state,dtype=torch.float32,device=device);v=torch.as_tensor(visual,dtype=torch.float32,device=device)
    return {'observation.state':(s-torch.tensor(stats['state_mean'],device=device))/torch.tensor(stats['state_std'],device=device),
            'observation.environment_state':(v-torch.tensor(stats['visual_mean'],device=device))/torch.tensor(stats['visual_std'],device=device)}


def predict(policy,packet,stats,device='cpu'):
    import torch
    policy.eval()
    with torch.inference_mode():
        state=packet['state']
        if stats.get('state_features')=='measured_geometry16' and len(state)==36:state=state[20:]
        require(len(state)==len(stats['state_mean']),'策略状态特征布局不符')
        output=policy.model(inputs(state[None],packet['visual'][None],stats,device))[0][0,0].cpu().numpy()
    require(np.isfinite(output).all(),'非有限策略输出')
    return int(np.argmax(output[2:])),np.clip(output[:2]*stats['offset_scale_m'],-.006,.006),output[2:]


def restore(path,device='cpu'):
    path=Path(path);m=json.loads((path/'goal_policy.json').read_text())
    require(m['kind']=='calibrated_visual_goal_ACT' and m['deployment_ready'] is False,'目标策略格式异常')
    require(digest(path/'model.safetensors')==m['weights_sha256'],'权重改变')
    return make_policy(device,path),m


def arrays(root,split,*,geometry_only=False):
    root=Path(root);m=json.loads((root/'dataset.json').read_text());result={k:[] for k in ('state','visual','offset','phase','valid','transition')}
    for name in m['splits'][split]:
        require(digest(root/name)==m['artifacts'][name],'数据改变')
        a=np.load(root/name);n=len(a['state']);idx=np.minimum(np.arange(n)[:,None]+np.arange(16)[None,:],n-1)
        result['state'].append(a['state']);result['visual'].append(a['visual'])
        result['offset'].append((a['goals'][idx,:2]-a['base_xy'][:,None,:])/m['normalization']['offset_scale_m'])
        result['phase'].append(a['phase'][idx]);result['valid'].append(np.arange(n)[:,None]+np.arange(16)[None,:]<n)
        previous=a['state'][:,29:33].argmax(1)
        result['transition'].append(a['phase']!=previous)
    result={k:np.concatenate(v) for k,v in result.items()}
    if geometry_only:
        result['state']=result['state'][:,20:]
        m['normalization']['state_mean']=m['normalization']['state_mean'][20:]
        m['normalization']['state_std']=m['normalization']['state_std'][20:]
        m['normalization']['state_features']='measured_geometry16'
        m['source_state_dim']=m['state_dim'];m['state_dim']=16
    return result,m
