#!/usr/bin/env python3
"""CPU-only ACT latent sensitivity audit. No optimizer, hardware or test split.

True future labels are used ONLY in the explicitly marked posterior diagnostic,
not normal inference; that branch cannot be deployed or scored as policy success.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from analyze_act_validation import load_snapshot, write_json
from lerobot_teacher_adapter import ExplicitFutureACTDataset, offline_cache
from prepare_teacher_dataset import digest, require
from teacher_dataset import checked_file
from test_act_local import prepare_batch

ROOT=Path(__file__).resolve().parents[2]


def posterior_parameters(model,batch):
    """Same encoder math as pinned ACT, with dropout off; diagnostic use only."""
    import torch
    n=len(batch['observation.state'])
    tokens=torch.cat((model.vae_encoder_cls_embed.weight[None].expand(n,-1,-1),
        model.vae_encoder_robot_state_input_proj(batch['observation.state'])[:,None],
        model.vae_encoder_action_input_proj(batch['action'])),dim=1)
    pos=model.vae_encoder_pos_enc.detach().permute(1,0,2)
    padding=torch.cat((torch.zeros(n,2,dtype=torch.bool),batch['action_is_pad']),dim=1)
    cls=model.vae_encoder(tokens.permute(1,0,2),pos_embed=pos,key_padding_mask=padding)[0]
    params=model.vae_encoder_latent_output_proj(cls)
    return params[:,:model.config.latent_dim],params[:,model.config.latent_dim:]


def run(run_path,output):
    output=Path(output).resolve();require(not output.exists(),'输出已存在')
    s=load_snapshot(run_path);offline_cache()
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from safetensors.torch import load_file
    torch.set_num_threads(4);torch.manual_seed(20261212)
    config=ACTConfig.from_pretrained(s['checkpoint']);config.device='cpu';config.pretrained_backbone_weights=None
    policy=ACTPolicy(config)
    policy.load_state_dict(load_file(s['checkpoint']/'model.safetensors',device='cpu'),strict=True)
    policy.eval()
    manifest=json.loads((s['dataset']/'adaptation.json').read_text())
    for path,sha in manifest['artifacts'].items():
        if path.startswith('validation/'):checked_file(s['dataset'],path,sha)
    dataset=ExplicitFutureACTDataset(s['dataset'],'validation',verify=False)
    std=np.asarray(s['config']['normalization']['action']['std'])
    worst=int(np.argmax((np.abs(s['arrays'][0]-s['arrays'][1])*std).mean((1,2))))
    indices=np.unique(np.r_[np.linspace(0,len(dataset)-1,128,dtype=int),worst])
    zs=torch.randn(4,len(indices),config.latent_dim)
    normal=[];posterior=[];random=[[] for _ in range(4)];mus=[];logvars=[]
    def predict_with_latent(obs,z):
        hook=policy.model.encoder_latent_input_proj.register_forward_pre_hook(lambda module,args:(z,))
        try:return policy.predict_action_chunk(obs).numpy()
        finally:hook.remove()
    with torch.inference_mode():
        for start in range(0,len(indices),8):
            rows=[dataset[int(i)] for i in indices[start:start+8]]
            obs=prepare_batch(rows,s['config']['normalization'],'cpu',targets=False)
            normal.append(policy.predict_action_chunk(obs).numpy())
            diagnostic=prepare_batch(rows,s['config']['normalization'],'cpu',targets=True)
            mu,logvar=posterior_parameters(policy.model,diagnostic)
            mus.append(mu.numpy());logvars.append(logvar.numpy())
            posterior.append(predict_with_latent(obs,mu))
            for k in range(4):random[k].append(predict_with_latent(obs,zs[k,start:start+len(rows)]))
            print(f'latent probe {min(start+len(rows),len(indices))}/{len(indices)}',flush=True)
    normal=np.concatenate(normal);posterior=np.concatenate(posterior);random=np.stack([np.concatenate(v) for v in random])
    mu=np.concatenate(mus);logvar=np.concatenate(logvars)
    kl=.5*(mu**2+np.exp(logvar)-1-logvar).sum(1)
    normal_diff=np.abs(normal-s['arrays'][0][indices])
    require(normal_diff.max()<.001,'CPU预测与既有MPS缓存差异超阈值，先核对实现')
    sensitivity=np.abs(random-normal[None])*std*180/np.pi
    posterior_change=np.abs(posterior-normal)*std*180/np.pi
    result={'checkpoint_epoch':s['best']['epoch'],'checkpoint_sha256':s['marker']['checkpoint_sha256'],
        'scope':'latent_sensitivity_diagnostic_not_policy_improvement','validation_indices':indices.tolist(),
        'validation_windows':len(indices),'latent_draws_per_window':4,'prior_distribution':'independent N(0,I), seed20261212',
        'maximum_cpu_vs_saved_mps_normalized_difference':float(normal_diff.max()),
        'posterior_diagnostic_uses_true_future_labels':True,'posterior_diagnostic_is_deployable':False,
        'posterior_mu_rms':float(np.sqrt((mu**2).mean())),
        'posterior_std_mean':float(np.exp(.5*logvar).mean()),'posterior_kl_sum_mean':float(kl.mean()),
        'random_latent_vs_zero_absolute_output_change_deg':{
            'mean':float(sensitivity.mean()),'p50':float(np.percentile(sensitivity,50)),
            'p95':float(np.percentile(sensitivity,95)),'max':float(sensitivity.max()),
            'first_step_mean':float(sensitivity[:,:,0].mean())},
        'posterior_mean_vs_zero_absolute_output_change_deg':{
            'mean':float(posterior_change.mean()),'p95':float(np.percentile(posterior_change,95)),
            'max':float(posterior_change.max())},
        'hardware_accessed':False,'test_split_evaluated':False,'optimizer_steps':0}
    output.mkdir(parents=True);write_json(output/'latent_probe.json',result)
    np.savez_compressed(output/'latent_probe_arrays.npz',indices=indices,normal=normal,random_latents=random,
                        posterior_mean_forecast=posterior,posterior_mu=mu,posterior_logvar=logvar)
    shutil.copyfile(__file__,output/'probe_source.py')
    for name,sha in s['protected_hashes'].items():require(digest(s['run']/name)==sha,'训练产物改变')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/act_v1_full_30ep_20261211')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.run,a.output)
