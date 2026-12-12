#!/usr/bin/env python3
"""Read-only attribution diagnostics for ACT direction disagreements, no hardware."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from analyze_act_validation import load_snapshot, write_json
from prepare_teacher_dataset import digest, require, reference_rad
from teacher_dataset import checked_file

ROOT = Path(__file__).resolve().parents[2]
DEG = 180 / np.pi


def counts(actual, predicted, mask=None):
    valid = np.abs(actual) >= 1
    if mask is not None:valid &= np.broadcast_to(mask, valid.shape)
    wrong = valid & (actual * predicted < 0)
    return {'moving_events':int(valid.sum()),'opposite_events':int(wrong.sum()),
            'opposite_fraction':float(wrong.sum()/valid.sum()) if valid.any() else None}


def quantiles(a):
    a = np.asarray(a)
    return dict(zip(('p0','p25','p50','p75','p95','p100'),map(float,np.percentile(a,[0,25,50,75,95,100])))) if a.size else None


def analyze(run, output):
    output = Path(output).resolve()
    require(not output.exists(),'不覆盖已有分析')
    s = load_snapshot(run)
    adaptation = json.loads((s['dataset']/'adaptation.json').read_text())
    source = (s['dataset']/adaptation['source_dataset_relative']).resolve()
    manifest = json.loads((source/'dataset.json').read_text())
    require(digest(source/'dataset.json')==adaptation['source_dataset_sha256'],'源数据集改变')
    def read_split(split):
        return [json.loads(line) for line in checked_file(source,split+'.jsonl',manifest['artifacts'][split+'.jsonl']).decode().splitlines()]
    val = read_split('validation');train = read_split('train')
    p,y,q = s['arrays'];stats=s['config']['normalization'];robot=s['config']['robot_snapshot']
    pred=p*np.array(stats['action']['std'])+stats['action']['mean']
    truth=y*np.array(stats['action']['std'])+stats['action']['mean']
    require(all(row['anchor_ns']==mapping['anchor_ns'] and row['episode_id']==mapping['source_episode_id']
                for row,mapping in zip(val,s['mapping'])) and len(val)==len(q),'源验证行与预测不匹配')
    np.testing.assert_allclose(q,[v['observation']['reference_state_rad'] for v in val],atol=1e-7)
    np.testing.assert_allclose(truth,[v['future_reference_rad'] for v in val],atol=1e-7)
    actual=(truth[:,0]-q)*DEG;delta=(pred[:,0]-q)*DEG
    moving=np.abs(actual)>=1;wrong=moving & (actual*delta<0)
    within=(pred[:,1]-pred[:,0])*DEG
    intercept=(2*pred[:,0]-pred[:,1]-q)*DEG
    np.testing.assert_allclose(intercept+within,delta,atol=1e-12)
    anchored=pred+(q-(2*pred[:,0]-pred[:,1]))[:,None,:]
    by_magnitude=[]
    for lo,hi in ((1,2),(2,5),(5,10),(10,float('inf'))):
        mask=(np.abs(actual)>=lo)&(np.abs(actual)<hi)
        by_magnitude.append({'true_motion_deg':[lo,hi if np.isfinite(hi) else None],**counts(actual,delta,mask)})
    output.mkdir(parents=True)
    raw_root=(source/manifest['source_root_relative']).resolve();raw={};max_label_error=0.;max_state_error=0.
    past=[];past_valid=[];age=[];skew=[];duration=[]
    for row in val:
        episode=row['episode_id']
        if episode not in raw:
            raw_rows=[json.loads(line) for line in checked_file(raw_root/episode,'frames.jsonl',manifest['source_fingerprints'][episode]['frames.jsonl']).decode().splitlines()]
            t=np.array([r['timing']['teacher_read_end_ns'] for r in raw_rows],dtype=np.int64)
            positions=reference_rad([r['observation']['state'] for r in raw_rows],robot)
            raw[episode]=(t,positions,raw_rows)
        t,positions,raw_rows=raw[episode];anchor=row['anchor_ns'];index=row['source_frame_index']
        interp=lambda times:np.stack([np.interp(np.asarray(times)-t[0],t-t[0],positions[:,j]) for j in range(6)],axis=-1)
        reconstructed=interp(row['target_times_ns'])
        max_label_error=max(max_label_error,float(np.max(np.abs(reconstructed-row['future_reference_rad']))))
        max_state_error=max(max_state_error,float(np.max(np.abs(positions[index]-row['observation']['reference_state_rad']))))
        past.append(interp(anchor-100_000_000));past_valid.append(anchor-100_000_000>=t[0])
        age.append(max(im['age_ms'] for im in row['observation']['images'].values()))
        skew.append(row['timing']['camera_arrival_skew_ms']);duration.append(row['timing']['state_age_ms'])
    require(max_label_error<1e-12 and max_state_error<1e-12,'原始位置不能精确重现标签/当前状态')
    past=np.asarray(past);past_valid=np.asarray(past_valid);previous=(q-past)*DEG
    velocity_pred=q[:,None,:]+(q-past)[:,None,:]*np.arange(1,17)[None,:,None]*.5
    phase={}
    for name,mask in (
            ('continuing_last_100ms',(np.abs(previous)>=1)&(previous*actual>0)),
            ('reversing_last_100ms',(np.abs(previous)>=1)&(previous*actual<0)),
            ('starting_or_recently_slow',np.abs(previous)<1)):
        mask &= past_valid[:,None]
        phase[name]=counts(actual,delta,mask)
    per_episode=[]
    for episode in sorted(raw):
        idx=np.array([i for i,r in enumerate(val) if r['episode_id']==episode])
        per_episode.append({'episode':episode,'windows':len(idx),**counts(actual[idx],delta[idx]),
                            'mae_deg':float(np.abs(pred[idx]-truth[idx]).mean()*DEG)})
    per_episode.sort(key=lambda e:e['opposite_events'],reverse=True)
    age_bins=[]
    for lo,hi in ((0,25),(25,50),(50,100),(100,151)):
        mask=(np.asarray(age)>=lo)&(np.asarray(age)<hi)
        age_bins.append({'max_camera_age_ms':[lo,hi],'windows':int(mask.sum()),**counts(actual,delta,mask[:,None])})
    # Nearest states from distinct training episodes. This deliberately excludes
    # images; disagreement establishes state-only ambiguity, not identical inputs.
    tq=np.array([r['observation']['reference_state_rad'] for r in train]);ty=np.array([r['future_reference_rad'][-1] for r in train])
    std=np.array(stats['state']['std']);tz=tq/std;vz=q/std
    episodes=sorted({r['episode_id'] for r in train})
    groups=[np.array([i for i,r in enumerate(train) if r['episode_id']==e]) for e in episodes]
    nearest=[];neighbors=[]
    for start in range(0,len(q),128):
        z=vz[start:start+128];d2=np.maximum((z*z).sum(1)[:,None]+(tz*tz).sum(1)[None,:]-2*z@tz.T,0)/6
        pick=np.stack([g[np.argmin(d2[:,g],axis=1)] for g in groups],axis=1)
        distances=np.take_along_axis(d2,pick,axis=1)
        order=np.argsort(distances,axis=1)[:,:5]
        neighbors.extend(np.take_along_axis(pick,order,axis=1))
        nearest.extend(np.sqrt(np.take_along_axis(distances,order,axis=1)))
    nearest=np.asarray(nearest);neighbors=np.asarray(neighbors)
    nd=(ty[neighbors]-tq[neighbors])*DEG
    pos=(nd>=3).sum(1);neg=(nd<=-3).sum(1)
    ambiguous=(pos>=2)&(neg>=2)
    future_moving=np.abs((truth[:,-1]-q)*DEG)>=3
    future_wrong=future_moving & (((truth[:,-1]-q)*(pred[:,-1]-q))<0)
    proximity={'nearest_distinct_episode_state_distance_normalized_rms':quantiles(nearest[:,0]),
        'neighbors':5,'horizon_s':.8,'min_direction_deg':3,
        'moving_events':int(future_moving.sum()),'state_neighbor_mixed_direction_events':int((ambiguous&future_moving).sum()),
        'opposite_events':int(future_wrong.sum()),'opposite_with_state_neighbor_mixed_direction':int((future_wrong&ambiguous).sum()),
        'limitation':'state-only nearest episodes; different images/tasks phases are not controlled, no proof of image-conditioned multimodality',
        'nearest_distance_for_windows_with_first_step_opposite':quantiles(nearest[wrong.any(1),0]),
        'nearest_distance_for_other_windows':quantiles(nearest[~wrong.any(1),0])}
    # A global time-shift scan is a diagnostic fit, not new training or deployment
    # latency compensation. All shifts evaluated on the same in-bounds windows.
    shifts=np.arange(-.5,.50001,.05);eligible=[]
    for row in val:
        t,_,_=raw[row['episode_id']]
        eligible.append(row['anchor_ns']-450_000_000>=t[0] and row['anchor_ns']+1_300_000_000<=t[-1])
    eligible=np.asarray(eligible);scan=[]
    for shift in shifts:
        labels=[]
        for i in np.flatnonzero(eligible):
            row=val[i];t,pos,_=raw[row['episode_id']]
            times=np.asarray(row['target_times_ns'],dtype=np.int64)+round(shift*1e9)
            labels.append(np.stack([np.interp(times-t[0],t-t[0],pos[:,j]) for j in range(6)],axis=-1))
        scan.append({'shift_s':float(round(shift,2)),'mae_deg':float(np.abs(pred[eligible]-labels).mean()*DEG)})
    bad=int(np.argmax(np.abs(pred-truth).mean((1,2))))
    sample_cases=[]
    for index in (bad,int(np.argmax(np.abs(delta-actual).mean(1)))):
        if any(c['validation_index']==index for c in sample_cases):continue
        n=neighbors[index]
        sample_cases.append({'validation_index':index,**s['mapping'][index],
            'time_s':val[index]['time_s'],'current_deg':(q[index]*DEG).tolist(),
            'predicted_deg':(pred[index]*DEG).tolist(),'true_deg':(truth[index]*DEG).tolist(),
            'past_100ms_delta_deg':previous[index].tolist(),
            'nearest_training_episodes':[{'episode':train[j]['episode_id'],'time_s':train[j]['time_s'],
                'normalized_state_distance':float(nearest[index,k]),'current_deg':(tq[j]*DEG).tolist(),
                'future_800ms_delta_deg':((ty[j]-tq[j])*DEG).tolist()} for k,j in enumerate(n)]})
    result={'run':str(s['run']),'checkpoint_epoch':s['best']['epoch'],'checkpoint_sha256':s['marker']['checkpoint_sha256'],
        'scope':'validation_only_offline_attribution_not_causal_proof','windows':len(q),'overall':counts(actual,delta),
        'first_step_magnitude_bins':by_magnitude,'wrong_predicted_magnitude_deg':quantiles(np.abs(delta[wrong])),
        'wrong_predicted_motion_under_1deg':int((wrong&(np.abs(delta)<1)).sum()),
        'first_step_decomposition':{'formula':'predicted_delta=(2*p50-p100-q)+(p100-p50)',
            'wrong_but_internal_slope_follows_teacher':int((wrong&(within*actual>0)).sum()),
            'wrong_and_internal_slope_opposes_teacher':int((wrong&(within*actual<0)).sum()),
            'intercept_abs_deg':quantiles(np.abs(intercept))},
        'anchor_counterfactual':{'formula':'p_corrected(t)=p(t)+q-(2*p50-p100)',
            'deployable_validation':False,'not_applied_to_policy':True,
            'first_step':counts(actual,(anchored[:,0]-q)*DEG),
            'first_step_mae_deg':float(np.abs(anchored[:,0]-truth[:,0]).mean()*DEG),
            'all_horizon_mae_deg':float(np.abs(anchored-truth).mean()*DEG)},
        'past_velocity_diagnostic':{'history_ms':100,'eligible_windows':int(past_valid.sum()),
            'first_step':counts(actual,(velocity_pred[:,0]-q)*DEG,past_valid[:,None]),
            'first_step_mae_deg':float(np.abs(velocity_pred[past_valid,0]-truth[past_valid,0]).mean()*DEG),
            'act_first_step_mae_on_same_windows_deg':float(np.abs(pred[past_valid,0]-truth[past_valid,0]).mean()*DEG),
            'all_horizon_mae_deg':float(np.abs(velocity_pred[past_valid]-truth[past_valid]).mean()*DEG),
            'not_a_grasp_policy':True},
        'phase':phase,'per_episode':per_episode,'camera_age_bins':age_bins,
        'timing_audit':{'raw_reproduced_windows':len(val),'max_target_reconstruction_error_rad':max_label_error,
            'max_current_reconstruction_error_rad':max_state_error,'state_age_ms':quantiles(duration),
            'max_camera_age_ms':quantiles(age),'camera_skew_ms':quantiles(skew),
            'common_windows_for_shift_scan':int(eligible.sum()),'time_shift_scan':scan,
            'note':'arrival timestamps are not exposure timestamps; scan is association, not evidence of an export offset'},
        'state_neighbors':proximity,'cases':sample_cases,
        'training_kl_loss_by_epoch':[{'epoch':e['epoch'],'kld_loss':e['train_epoch_average']['kld_loss']} for e in s['history']],
        'hardware_accessed':False,'test_split_evaluated':False,'optimizer_steps':0,'deployment_ready':False}
    write_json(output/'direction_analysis.json',result)
    shutil.copyfile(__file__,output/'analysis_source.py')
    # Store only derived arrays useful for independently reproducing the plots.
    np.savez_compressed(output/'diagnostic_arrays.npz',prediction_deg=pred*DEG,target_deg=truth*DEG,
                        current_deg=q*DEG,past_100ms_delta_deg=previous,nearest_indices=neighbors,nearest_distances=nearest)
    for name,sha in s['protected_hashes'].items():require(digest(s['run']/name)==sha,'训练产物发生改变')
    return result


def report(output):
    """Render the existing numeric audits; does not alter source predictions."""
    from analyze_bc_validation import line_chart
    output=Path(output).resolve()
    r=json.loads((output/'direction_analysis.json').read_text())
    # This prose interprets the investigated checkpoint, rather than silently
    # reusing its concrete findings for a different future experiment.
    require(r['checkpoint_sha256']=='b91889c5c1e1bf936118bbd62dc5298dad6221459170c4850cf3f0ffeba87d8b'
            and r['windows']==1609,'此报告解释模板仅适用本次第25轮检查点；其他运行可使用数值诊断')
    latent=json.loads((output/'latent_probe/latent_probe.json').read_text())
    a=np.load(output/'diagnostic_arrays.npz',allow_pickle=False)
    p,y,q=[a[key] for key in ('prediction_deg','target_deg','current_deg')]
    delta=p[:,0]-q;actual=y[:,0]-q;internal=p[:,1]-p[:,0]
    wrong=(np.abs(actual)>=1)&(actual*delta<0)
    fixed=p+(q-(2*p[:,0]-p[:,1]))[:,None,:]
    fixed_wrong=(np.abs(actual)>=1)&(actual*(fixed[:,0]-q)<0)
    candidates=np.argwhere(wrong&(actual*internal>0)&(np.abs(actual)<2)&(np.abs(delta)>.3)&(np.abs(delta)<1.5))
    # A representative small first-step reversal, not just the largest error.
    chosen=min(candidates,key=lambda ij:abs(abs(delta[tuple(ij)])-.943)+abs(abs(actual[tuple(ij)])-1.5))
    idx,joint=map(int,chosen)
    examples=[('start_offset',idx,joint),('wrong_future',r['cases'][0]['validation_index'],2)]
    for name,i,j in examples:
        times=np.arange(17)*.05
        line_chart(output/(name+'.svg'),[
            ('Teacher reference',list(zip(times,np.r_[q[i,j],y[i,:,j]])),'#16a34a'),
            ('ACT (t=0 extrapolated)',list(zip(times,np.r_[2*p[i,0,j]-p[i,1,j],p[i,:,j]])),'#ea580c'),
            ('Anchor-only diagnostic',list(zip(times,np.r_[q[i,j],fixed[i,:,j]])),'#2563eb')],
            title=f'Validation {i}, ID{j+1}: recorded-input forecast',xlabel='Future time (s)',ylabel='Reference angle (deg)')
    extra={'first_step_fixed_original_wrong_corrected':int((wrong&~fixed_wrong).sum()),
        'first_step_fixed_original_correct_newly_wrong':int((~wrong&fixed_wrong).sum()),
        'first_step_fixed_persistent_wrong':int((wrong&fixed_wrong).sum()),
        'horizon_800ms_original':counts(y[:,-1]-q,p[:,-1]-q),
        'horizon_800ms_anchor_only':counts(y[:,-1]-q,fixed[:,-1]-q),
        'typical_offset_example':{'validation_index':idx,'joint_id':joint+1,
            'current_deg':float(q[idx,joint]),'target50_deg':float(y[idx,0,joint]),
            'prediction50_deg':float(p[idx,0,joint]),'prediction100_deg':float(p[idx,1,joint])},
        'full_validation_episodes':10,'latent_probe_windows':latent['validation_windows']}
    write_json(output/'additional_diagnostics.json',extra)
    train_audit=json.loads((output.parent/'validation_review_20261212/analysis.json').read_text())['model_verification']
    snapshot=load_snapshot(Path(r.get('run',output.parent)))
    first_best=min(snapshot['history'],key=lambda e:e['validation']['first_step_mae_deg'])
    extra['best_first_step_epoch']=first_best['epoch']
    extra['best_first_step_mae_deg']=first_best['validation']['first_step_mae_deg']
    write_json(output/'additional_diagnostics.json',extra)
    # Show the actual two-camera inputs for the bad window and its state-nearest
    # training examples. Neighbors are NOT selected using image similarity.
    import io
    from PIL import Image,ImageDraw,ImageFont,ImageOps
    adaptation=json.loads((snapshot['dataset']/'adaptation.json').read_text())
    source=(snapshot['dataset']/adaptation['source_dataset_relative']).resolve()
    manifest=json.loads((source/'dataset.json').read_text())
    raw=(source/manifest['source_root_relative']).resolve()
    def rows(split):
        return [json.loads(v) for v in checked_file(source,split+'.jsonl',manifest['artifacts'][split+'.jsonl']).decode().splitlines()]
    val,train=rows('validation'),rows('train');case=r['cases'][0]
    images=[(f'Validation #{case["validation_index"]}; elbow future delta {case["true_deg"][-1][2]-case["current_deg"][2]:+.2f} deg',val[case['validation_index']])]
    for k,n in enumerate(case['nearest_training_episodes'][:2]):
        row=next(v for v in train if v['episode_id']==n['episode'] and v['time_s']==n['time_s'])
        images.append((f'Train neighbor {k+1}; elbow future delta {n["future_800ms_delta_deg"][2]:+.2f} deg',row))
    canvas=Image.new('RGB',(800,350*len(images)),(22,28,36));draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
    except OSError:font=ImageFont.load_default()
    for i,(label,row) in enumerate(images):
        draw.text((12,i*350+6),label,font=font,fill='white')
        for j,channel in enumerate(('workspace','wrist')):
            info=row['observation']['images'][channel]
            im=Image.open(io.BytesIO(checked_file(raw/row['episode_id'],info['path'],info['sha256']))).convert('RGB')
            if info['rotation_clockwise_deg']:im=im.rotate(-info['rotation_clockwise_deg'],expand=True)
            im=ImageOps.contain(im,(390,292));canvas.paste(im,(j*400+(400-im.width)//2,i*350+48))
            draw.text((j*400+12,i*350+28),channel,font=font,fill=(180,205,220))
    canvas.save(output/'source_observation_comparison.png')
    lines=['# ACT反向预测原因诊断（2026-12-12）','',
        '结论：首步方向异常主要表现为绝对预测起点偏移；较远未来还存在趋势/动作阶段判断偏差。缺少历史状态和潜变量退化为单一预测是有证据支持的结构问题，不能把所有反向归结为多峰平均或实体PID。','',
        '范围：第25轮固定检查点、完整验证集10条演示/1609个窗口。反向以教师+50ms相对当前变化至少1°为条件；2871个关节点中639个反向（22.26%）。窗口有重叠，关节点不是独立试验；不估计抓取成功率。','',
        '## 1. 起点偏差是首步反向的主要表现','',
        '模型预测16个未来绝对参考角，没有把当前角度作为预测轨迹的固定起点，也没有专门的首步/速度/方向约束。官方ACT对16步归一化绝对角L1等权，首步只占1/16；验证选优也是全时域L1。','',
        '将首步增量精确拆成：`p50−q = (2p50−p100−q) + (p100−p50)`。第一项是按前两个预测点线性外推的起点偏移；第二项是预测内部的50ms变化。该拆分是诊断，不假设真实运动严格匀速。','',
        '- 639个反向点中，528个（82.6%）内部预测趋势仍与教师首步同向，111个内部趋势也反向。',
        '- 340/639个反向点预测反向移动不足1°，反向幅度中位数0.943°。不能把全部22.3%理解为大幅走反。',
        '- 仅对齐估计起点：首步反向639→219（22.26%→7.63%），MAE 1.423°→0.599°，全时域MAE 4.019°→3.790°。',
        f'- 该诊断纠正{extra["first_step_fixed_original_wrong_corrected"]}个原反向点，同时新增{extra["first_step_fixed_original_correct_newly_wrong"]}个反向点；没有将此规则接入策略或执行层。','',
        f'典型例子：验证{idx}/ID{joint+1}，当前{q[idx,joint]:.2f}°，教师+50ms目标{y[idx,0,joint]:.2f}°；模型目标{p[idx,0,joint]:.2f}°，随后+100ms目标{p[idx,1,joint]:.2f}°。模型在自身轨迹里朝正确方向变化，但首个目标位于当前角的反方向。','',
        f'![首步起点偏差]({output/"start_offset.svg"})','',
        '## 2. 当前输入没有历史运动信息','',
        '检查点配置为n_obs_steps=1，输入只有一帧双相机和当前6轴参考角；没有历史角度、速度或时间间隔特征。同一姿态是在接近物体、抬起、返回，单帧未必足够区分。','',
        '用过去100ms真实记录估计速度，仅作短期趋势对照：1589个有足够历史的窗口，2846个明显运动关节点中只有2个首步反向（0.070%）；首步MAE 0.285°，同批ACT为1.429°。历史插值所用记录均在当前时刻之前。',
        '但恒速外推全0.8s MAE为5.387°，差于ACT。它说明历史对首步有用，不是可直接替代视觉策略的抓取控制器。','',
        '分组后：持续运动反向率21.4%，此前100ms运动较小/刚启动为40.0%；在该1°阈值下未检出强反转样本，因此本批统计不支持“反向主要集中于真实转折点”的说法。','',
        '## 3. 当前CVAE没有表现出有效的多路线分支','',
        'LeRobot实现训练时由当前角度与真实未来编码潜变量，正常推理使用z=0。固定检查点129个验证窗口、每窗4个N(0,I)潜变量抽样的离线敏感性检查显示：','',
        f'- 训练第25轮平均KL约1.10e−4；诊断后验KL {latent["posterior_kl_sum_mean"]:.3g}，均值RMS {latent["posterior_mu_rms"]:.5f}、标准差均值{latent["posterior_std_mean"]:.5f}，接近标准正态。',
        f'- 更换潜变量后，输出变化平均{latent["random_latent_vs_zero_absolute_output_change_deg"]["mean"]:.3f}°，P95 {latent["random_latent_vs_zero_absolute_output_change_deg"]["p95"]:.3f}°，不足以表达相差数十度的动作路线。',
        '- 此结果强烈提示后验塌缩/解码器忽略潜变量；当前模型不能因“使用ACT/CVAE”就视为已学会选择多个动作峰。',
        '- 当前KL权重为10；未做权重、训练日程的对照，不能认定单是该权重造成了塌缩。',
        '- 后验参数诊断使用真实未来标签，仅用于检查编码器；正常预测和随机潜变量试验没有未来输入。没有用标签选择“最佳采样”或宣称部署改善。','',
        '但这不证明每个反向点由“多个正确路线取平均”造成。训练损失是L1，不能简单称为均值；z=0也不是自动选择概率最大的路线。要确认多路线歧义，需要控制图像、状态和任务条件后分析分支。','',
        '## 4. 大幅错误还涉及泛化和动作阶段','',
        f'同一固定模型、同样z=0推理，训练抽样1024窗口MAE {train_audit["fixed_checkpoint_train_sample"]["mae_deg"]:.3f}°，验证4.019°；首步反向训练抽样9.83%，验证22.26%。这支持泛化差距，但不能由窗口数推导需要再采多少条。',
        '最差回放的肘部当前13.45°，教师+800ms为19.28°，预测−25.34°；起点对齐后约−22.51°，仍然错误。它属于未来趋势偏差，不能用小幅起点修正解释。',
        '其5条最近的不同训练episode状态邻居，肘部未来0.8s都在减少约13～49°，而该验证点要求增加约5.83°，与模型偏向训练中另一运动趋势相符。但这里仅匹配关节状态，图像未控制，不能据此证明相同完整观测存在多个正确峰。','',
        '原始画面复核：该最差样本的双视角均未清晰呈现红色目标物块；相似关节状态的一个训练样本可以看到物块，另一个也看不到。目标可见性和任务阶段需要单独核验，这与阶段判断困难相符，但本次没有对全数据做物体可见性标注，不能量化它解释了多少反向。','',
        f'![最差样本与状态邻居的实际双相机输入]({output/"source_observation_comparison.png"})','',
        f'![远期趋势偏差]({output/"wrong_future.svg"})','',
        '## 5. 不支持的主因与剩余不确定性','',
        '- **PID/重力**：反向已经存在于保存的教师参考预测中，没有学生跟随反馈或实体执行介入，不能用PID解释这一批离线反向。',
        '- **统一轴反号**：每个轴多数点同向；可逆仿真映射不能制造参考空间中已有的方向差异，物理零位仍需单独标定。',
        '- **已修正的数据时间配对再次错位**：1609窗口当前角与原始位置完全一致，所有未来标签从原始读取结束时刻重建，最大差4.44e−16 rad。状态年龄中位数0.0094ms。',
        '- **相机延迟**：到达帧龄中位数23.9ms、P95 34.4ms；0～25ms与25～50ms组首步反向率21.9%和22.5%，没有明显集中于较旧帧。全局时间平移−50ms在共同1421窗口上仅将全时域MAE从4.170°降到4.076°（约2.3%）。不足以解释主要现象，但到达时间不等于曝光时间，隐藏曝光/缓冲延迟仍未测。','',
        '## 下一步优先级','',
        '1. 保持现有检查点与数据不变，做对照训练：当前角作为残差基准，输出未来位移，显式约束/加权首步和短时变化。',
        '2. 加入按真实时间间隔计算的短历史角度/速度，或带历史的观测输入，单独评价首步反向及保持段漂移。',
        '3. 在前两项改善后再诊断路线分支：核对图像条件、阶段覆盖、潜变量KL与采样多样性，再决定调整CVAE训练或比较其他分布策略。',
        '4. 起点对齐仅保留为诊断基线；正式改动须重新验证全时域、停稳段、关节边界与仿真轨迹。此次未修改策略、PID、训练数据或执行代码。','',
        '复现：`analyze_act_direction.py --output <新目录>`，再运行`probe_act_latent.py --output <该目录>/latent_probe`，最后`analyze_act_direction.py --output <该目录> --report-only`。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__,output/'report_source.py')
    return extra


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/act_v1_full_30ep_20261211')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output),ensure_ascii=False,indent=2));raise SystemExit
    r=analyze(args.run,args.output)
    print(json.dumps({k:v for k,v in r.items() if k not in ('cases','training_kl_loss_by_epoch')},ensure_ascii=False,indent=2))
