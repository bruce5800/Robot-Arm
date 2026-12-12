#!/usr/bin/env python3
"""Audit saved ACT validation and optionally re-infer frozen weights, no optimizer.

Incomplete training is reported as incomplete, never turned into a 30-epoch result.
Only train (fixed diagnostic sample) and validation are supported for inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from prepare_teacher_dataset import digest, require
from teacher_dataset import checked_file
from train_act import prediction_metrics
from analyze_bc_validation import line_chart

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load_snapshot(run):
    run = Path(run).resolve()
    config = json.loads((run/'run_config.json').read_text())
    history = json.loads((run/'history.json').read_text())
    best = json.loads((run/'best.json').read_text())
    require(history and [e['epoch'] for e in history] == list(range(1, len(history)+1)), '完整轮次历史不连续')
    require(len(history) <= config['settings']['epochs'], '完整轮数超过计划')
    selected = min(history, key=lambda e: e['validation']['normalized_l1'])
    require(config['selection_metric'] == 'validation_normalized_l1'
            and best['epoch'] == selected['epoch'] and best['checkpoint'] == selected['checkpoint'], '检查点不是既定验证L1选出的最佳')
    require(best['validation'] == selected['validation'], '最佳指标与历史不符')
    checkpoint = (run/best['checkpoint']).resolve()
    require(checkpoint.is_relative_to(run/'checkpoints'), '检查点路径越界')
    marker = json.loads((checkpoint/'LOCAL_OFFLINE_ONLY.json').read_text())
    require(marker['epoch'] == best['epoch'] and marker['metrics'] == best['validation'], '权重元数据与最佳记录不符')
    require(marker['checkpoint_sha256'] == digest(checkpoint/'model.safetensors'), '检查点内容哈希不符')
    require(marker['deployment_ready'] is False and config['test_split_used'] is False
            and marker['adaptation_sha256'] == config['adaptation_sha256'], '部署/留测或数据来源声明异常')
    dataset = Path(config['dataset'])
    require(digest(dataset/'adaptation.json') == config['adaptation_sha256'], '适配数据清单改变')
    adaptation = json.loads((dataset/'adaptation.json').read_text())
    for name in ('source_normalization.json', 'source_robot_snapshot.json', 'validation_source_index.jsonl'):
        checked_file(dataset, name, adaptation['artifacts'][name])
    require(json.loads((dataset/'source_normalization.json').read_text()) == config['normalization'], '归一化与本次训练不一致')
    mapping = [json.loads(line) for line in (dataset/'validation_source_index.jsonl').read_text().splitlines()]
    arrays = np.load(run/'best_validation_predictions.npz', allow_pickle=False)
    p, y, q = [arrays[k] for k in ('predicted_normalized', 'target_normalized', 'current_reference_rad')]
    require(len(mapping) == len(p) == config['validation_windows'], '验证窗口数量不一致')
    metrics = prediction_metrics(p, y, q, config['normalization'], config['robot_snapshot'])
    for key, actual in metrics.items():
        expected = best['validation'][key]
        if actual is None or type(actual) is bool:
            require(actual == expected, f'保存预测无法重现指标：{key}')
        else:
            require(np.allclose(actual, expected, atol=1e-9, rtol=1e-9), f'保存预测无法重现指标：{key}')
    completed = (run/'result.json').exists()
    if completed:
        result = json.loads((run/'result.json').read_text())
        require(result['completed'] is True and result['epochs_completed'] == config['settings']['epochs'] == len(history), '完成记录与历史不符')
    else:
        require(len(history) < config['settings']['epochs'], '轮次齐全但缺结束记录，需另查收尾状态')
    progress = json.loads((run/'progress.json').read_text())
    files = ['run_config.json', 'history.json', 'best.json', 'progress.json', 'best_validation_predictions.npz',
             f'{best["checkpoint"]}/model.safetensors', f'{best["checkpoint"]}/LOCAL_OFFLINE_ONLY.json']
    return {'run': run, 'config': config, 'history': history, 'best': best, 'marker': marker,
            'checkpoint': checkpoint, 'dataset': dataset, 'mapping': mapping, 'arrays': (p, y, q),
            'metrics': metrics, 'completed': completed, 'progress': progress,
            'protected_hashes': {name: digest(run/name) for name in files}}


def detailed_metrics(p, y, q, stats, robot):
    basic = prediction_metrics(p, y, q, stats, robot)
    scale, mean = np.asarray(stats['action']['std']), np.asarray(stats['action']['mean'])
    pred, truth = p*scale+mean, y*scale+mean
    errors = np.abs(pred-truth)*180/np.pi
    hold = np.abs(q[:, None, :]-truth)*180/np.pi
    goals = pred*4096/(2*np.pi)+np.array([j['student_zero'] for j in robot['joints']])
    low, high = [np.array([j['student_range'][i] for j in robot['joints']]) for i in (0, 1)]
    outside = (goals < low) | (goals > high)
    overshoot = np.maximum(np.maximum(low-goals, goals-high), 0)
    delta = (truth[:, 0]-q)*180/np.pi
    predicted_delta = (pred[:, 0]-q)*180/np.pi
    moving = np.abs(delta) >= 1.0
    wrong = moving & (delta*predicted_delta < 0)
    return dict(basic,
        improvement_over_hold_percent=((1-basic['mae_deg']/basic['hold_mae_deg'])*100 if basic['hold_mae_deg'] > 1e-12 else None),
        first_step_worse_than_hold_percent=((basic['first_step_mae_deg']/basic['hold_first_step_mae_deg']-1)*100
                                           if basic['hold_first_step_mae_deg'] > 1e-12 else None),
        scalar_absolute_error_max_deg=float(errors.max()), per_joint_p95_deg=np.percentile(errors,95,axis=(0,1)).tolist(),
        per_joint_hold_mae_deg=hold.mean(axis=(0,1)).tolist(), first_step_per_joint_mae_deg=errors[:,0].mean(axis=0).tolist(),
        first_step_per_joint_hold_mae_deg=hold[:,0].mean(axis=0).tolist(),
        outside_points=int(outside.sum()), total_scalar_points=int(outside.size),
        windows_with_outside=int(outside.any(axis=(1,2)).sum()), per_joint_outside_points=outside.sum(axis=(0,1)).tolist(),
        first_step_outside_points=int(outside[:,0].sum()), maximum_overshoot_ticks=float(overshoot.max()),
        per_joint_maximum_overshoot_ticks=overshoot.max(axis=(0,1)).tolist(),
        direction_diagnostic={'threshold_true_first_step_motion_deg':1.0,'moving_scalar_events':int(moving.sum()),
                              'strict_opposite_direction_events':int(wrong.sum()),
                              'opposite_fraction_among_moving':float(wrong.sum()/moving.sum()) if moving.any() else None})


def verify_inference(snapshot, device, train_count=1024):
    from lerobot_teacher_adapter import ExplicitFutureACTDataset, CAMERAS, offline_cache
    from test_act_local import prepare_batch
    offline_cache()
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from safetensors.torch import load_file
    require(device != 'mps' or torch.backends.mps.is_available(), '当前进程无法访问MPS，不静默回退')
    torch.set_num_threads(4)
    config = ACTConfig.from_pretrained(snapshot['checkpoint'])
    config.pretrained_backbone_weights = None
    config.device = device
    policy = ACTPolicy(config)
    policy.load_state_dict(load_file(snapshot['checkpoint']/'model.safetensors', device='cpu'), strict=True)
    policy.to(device).eval()
    validation = ExplicitFutureACTDataset(snapshot['dataset'], 'validation')
    stats = snapshot['config']['normalization']; robot = snapshot['config']['robot_snapshot']

    def infer(dataset, indices, image_permutation=False):
        require(dataset.split in ('train', 'validation'), '分析禁止留测推理')
        predictions, targets, current = [], [], []
        ablations = {k: [] for k in ('shuffle_workspace', 'shuffle_wrist', 'shuffle_both_paired')}
        permutation = np.roll(np.arange(len(dataset)), len(dataset)//2)
        with torch.no_grad():
            for start in range(0, len(indices), 8):
                chosen = indices[start:start+8]
                rows = [dataset[int(i)] for i in chosen]
                obs = prepare_batch(rows, stats, device, targets=False)
                predictions.append(policy.predict_action_chunk(obs).cpu().numpy())
                target = np.stack([row['action'].numpy() for row in rows])
                targets.append((target-np.asarray(stats['action']['mean']))/np.asarray(stats['action']['std']))
                current.append(np.stack([row['observation.state'].numpy() for row in rows]))
                if image_permutation:
                    other = [dataset[int(permutation[i])] for i in chosen]
                    mixed = prepare_batch(other, stats, device, targets=False)
                    for name, cameras in (('shuffle_workspace', ('workspace',)), ('shuffle_wrist', ('wrist',)),
                                          ('shuffle_both_paired', CAMERAS)):
                        modified = dict(obs)
                        for c in cameras: modified[f'observation.images.{c}'] = mixed[f'observation.images.{c}']
                        ablations[name].append(policy.predict_action_chunk(modified).cpu().numpy())
                if start % 256 == 0:
                    print(f'inference {dataset.split}: {min(start+8,len(indices))}/{len(indices)}', flush=True)
        return tuple(map(np.concatenate, (predictions, targets, current))), {
            k: np.concatenate(v) for k,v in ablations.items() if v}

    normal, variants = infer(validation, np.arange(len(validation)), True)
    max_diff = float(np.max(np.abs(normal[0]-snapshot['arrays'][0])))
    require(np.allclose(normal[0], snapshot['arrays'][0], atol=2e-5, rtol=1e-4)
            and np.allclose(normal[1], snapshot['arrays'][1], atol=1e-9, rtol=0)
            and np.array_equal(normal[2], snapshot['arrays'][2]), '重载模型/数据不能复现保存的最佳验证预测')
    train = ExplicitFutureACTDataset(snapshot['dataset'], 'train', verify=False)
    indices = np.linspace(0,len(train)-1,min(train_count,len(train)),dtype=int)
    train_arrays, _ = infer(train, indices)
    train_metrics = detailed_metrics(*train_arrays, stats, robot)
    return {'device': device, 'strict_checkpoint_reload_passed': True,
            'all_validation_predictions_reproduced': True, 'maximum_normalized_prediction_difference': max_diff,
            'fixed_checkpoint_train_sample': train_metrics, 'train_sample_indices': indices.tolist(),
            'image_permutations': {k: prediction_metrics(v,normal[1],normal[2],stats,robot) for k,v in variants.items()},
            'optimizer_steps': 0, 'test_split_evaluated': False, 'hardware_accessed': False}


def analyze(run, output, verify_device=None):
    output = Path(output).resolve()
    require(not output.exists(), '分析输出已存在，禁止覆盖')
    s = load_snapshot(run)
    cfg=s['config']; stats=cfg['normalization']; robot=cfg['robot_snapshot']; p,y,q=s['arrays']
    metrics = detailed_metrics(p,y,q,stats,robot)
    episodes = np.array([row['source_episode_id'] for row in s['mapping']])
    per_episode = {e: detailed_metrics(p[episodes==e],y[episodes==e],q[episodes==e],stats,robot) for e in sorted(set(episodes))}
    err = np.abs((p-y)*np.asarray(stats['action']['std']))*180/np.pi
    worst = []
    for i in np.argsort(err.mean(axis=(1,2)))[-5:][::-1]:
        worst.append(dict(s['mapping'][int(i)], validation_index=int(i), mae_deg=float(err[i].mean()),
                          first_step_per_joint_error_deg=err[i,0].tolist()))
    verification = verify_inference(s, verify_device) if verify_device else None
    report = {'planned_epochs':cfg['settings']['epochs'],'complete_epochs':len(s['history']),
              'training_completion_record_exists':s['completed'],
              'scope':'complete_training' if s['completed'] else 'best_available_from_incomplete_training_NOT_final_30_epochs',
              'last_progress_record':{k:s['progress'].get(k) for k in ('status','updated_at','current_epoch','global_step','epochs_completed')},
              'best_epoch':s['best']['epoch'],'selection_metric':cfg['selection_metric'],
              'checkpoint':str(s['checkpoint']),'checkpoint_sha256':s['marker']['checkpoint_sha256'],
              'completed_epoch_compute_time_s':sum(e['epoch_elapsed_s'] for e in s['history']),
              'validation':metrics,'per_episode':per_episode,'worst_windows':worst,'model_verification':verification,
              'protected_hashes':s['protected_hashes'],'optimizer_steps_during_analysis':0,
              'test_split_evaluated':False,'hardware_accessed':False,'deployment_ready':False}
    output.mkdir(parents=True)
    write_json(output/'analysis.json',report)
    shutil.copyfile(Path(__file__),output/'analysis_source.py')
    line_chart(output/'validation_epochs.svg', [
        ('Validation normalized L1',[(e['epoch'],e['validation']['normalized_l1']) for e in s['history']],'#2563eb')],
        title=f'ACT: {len(s["history"])}/{cfg["settings"]["epochs"]} complete epochs; best={s["best"]["epoch"]}',xlabel='Complete epoch',ylabel='Normalized L1')
    offsets=json.loads((s['dataset']/'adaptation.json').read_text())['future_offsets_s']
    line_chart(output/'horizon_errors.svg',[
        ('ACT best available',list(zip(offsets,metrics['per_horizon_mae_deg'])),'#2563eb'),
        ('Hold current reference',list(zip(offsets,metrics['hold_per_horizon_mae_deg'])),'#64748b')],
        title='Validation prediction error by future horizon',xlabel='Future offset (s)',ylabel='MAE (deg)')
    lines=['# ACT当前最佳模型验证分析（并非30轮最终结果）' if not s['completed'] else '# ACT最终验证分析', '',
        f'计划{cfg["settings"]["epochs"]}轮，完整保存{len(s["history"])}轮；最佳为第{s["best"]["epoch"]}轮，按既定验证归一化L1选优。',
        f'完成记录存在：{s["completed"]}；最后进度时间：{s["progress"]["updated_at"]}，第{s["progress"]["current_epoch"]}轮、第{s["progress"]["global_step"]}步。',
        '缺少完成记录时不能称为已完成30轮；日志未给出中断原因，本分析不擅自补跑或修改训练状态。', '',
        '## 总体与闭环短板', '', '| 指标 | ACT | 保持当前参考 |', '|---|---:|---:|',
        f'| 全未来时域MAE | {metrics["mae_deg"]:.3f}° | {metrics["hold_mae_deg"]:.3f}° |',
        f'| +50ms首步MAE | {metrics["first_step_mae_deg"]:.3f}° | {metrics["hold_first_step_mae_deg"]:.3f}° |',
        f'| +800ms MAE | {metrics["last_step_mae_deg"]:.3f}° | {metrics["hold_per_horizon_mae_deg"][-1]:.3f}° |',
        f'| 低运动量{metrics["low_motion_windows"]}窗口MAE | {metrics["low_motion_mae_deg"]:.3f}° | {metrics["low_motion_hold_mae_deg"]:.3f}° |', '',
        f'整体优于保持约{metrics["improvement_over_hold_percent"]:.1f}%，但首步反而高约{metrics["first_step_worse_than_hold_percent"]:.1f}%。收益主要来自较远未来，不能把全时域均值改善当成实时控制首步已合格。',
        f'绝对误差P95 {metrics["p95_absolute_error_deg"]:.2f}°，最大单关节单时刻误差{metrics["scalar_absolute_error_max_deg"]:.2f}°。', '',
        '## 逐轴', '', '| ID / 轴 | ACT MAE | 保持MAE | ACT P95 |', '|---|---:|---:|---:|']
    for i,j in enumerate(robot['joints']):
        lines.append(f'| {j["id"]} / {j.get("name", "")} | {metrics["per_joint_mae_deg"][i]:.3f}° | {metrics["per_joint_hold_mae_deg"][i]:.3f}° | {metrics["per_joint_p95_deg"][i]:.2f}° |')
    lines += ['', '## 边界与来源', '',
        f'未裁剪预测中，{metrics["outside_points"]}/{metrics["total_scalar_points"]}个关节未来点越界（{metrics["outside_points_fraction"]*100:.4f}%），涉及{metrics["windows_with_outside"]}/{metrics["windows"]}窗口（{metrics["windows_with_outside_fraction"]*100:.3f}%）。这不是抓取失败率。',
        f'各轴越界点：{metrics["per_joint_outside_points"]}；最大越界{metrics["maximum_overshoot_ticks"]:.2f}刻度。',
        f'只分析完整验证集{len(per_episode)}条演示、{len(p)}个窗口，未使用留测。教师派生参考预测误差不是学生跟随误差，也不是末端毫米精度或夹爪开口误差。',
        '模型与标定、ID5跨零/绕线保护仍独立；保持deployment_ready=false，不能直接发出预测目标。', '', '## 学习曲线与泛化', '',
        f'在现有完整轮次中，第{s["best"]["epoch"]}轮是最佳。应看完整验证曲线，不能套用旧CNN第4轮后整体恶化的结论。训练epoch后验L1与验证latent-zero L1条件不同，不直接拿两者比值宣称泛化差距。']
    if verification:
        t=verification['fixed_checkpoint_train_sample']
        lines += [f'已严格重载最佳权重并复现全部验证预测，最大归一化数值差{verification["maximum_normalized_prediction_difference"]:.3g}。',
            f'同一固定模型、同样latent-zero推理：训练抽样{t["windows"]}窗口MAE {t["mae_deg"]:.3f}°，验证MAE {metrics["mae_deg"]:.3f}°（比值{metrics["mae_deg"]/max(t["mae_deg"],1e-12):.2f}）。抽样不代表完整训练集指标。', '',
            '| 视觉诊断 | 验证MAE |', '|---|---:|']
        for k,v in verification['image_permutations'].items(): lines.append(f'| {k} | {v["mae_deg"]:.3f}° |')
        lines += ['图像置换只说明模型对视觉有敏感性，置换会造成视觉/关节不一致，不证明已识别物体或学会闭环抓取。']
    lines += ['', '## 下一步建议（本次未实施）', '',
        '- 优先对照当前参考＋未来增量的残差预测、首步/近端目标加权，以及因果关节历史/速度。只用原始过去记录，不跨拒绝片段、不用未来输入。ACT当前单观测配置不能只把n_obs_steps改大就得到多帧支持。',
        '- 复核最差验证窗口、快速动作切换和夹爪接触阶段的一致性；不要把模型预测错误简单归因于PID。',
        '- 训练只保存模型、未保存优化器完整状态；若要补足30轮，需明确是新优化器的继续训练，不能声称无损续训。本次不自动启动。',
        '- 改进仍在固定训练/验证划分内比较，留测只在方案冻结后评价；实际部署前另验视觉/坐标分布、近端误差、限位/速度/反馈超时与ID5执行保护。', '',
        f'![验证曲线]({output/"validation_epochs.svg"})', '', f'![未来步误差]({output/"horizon_errors.svg"})', '',
        '所有角度为编码器映射的参考角度。重叠窗口不是独立任务试验，现有同日同场景验证不能证明跨天或新物体泛化。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    for name,sha in s['protected_hashes'].items(): require(digest(s['run']/name)==sha,'分析期间训练记录/检查点发生变化')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/act_v1_full_30ep_20261211')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-model',choices=('cpu','mps'))
    args=parser.parse_args()
    report=analyze(args.run,args.output,args.verify_model)
    print(json.dumps({k:report[k] for k in ('scope','complete_epochs','best_epoch','validation')},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
