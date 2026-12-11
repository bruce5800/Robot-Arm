#!/usr/bin/env python3
"""Analyze a COMPLETED training run on validation only; never use test or hardware.

The chosen checkpoint is frozen. Image permutation is diagnostic, not another
round of model selection. Joint errors are future-reference prediction errors,
not measured student tracking errors or grasp success rates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import torch

from bc_model import FutureChunkBC
from teacher_dataset import TeacherTrajectoryDataset
from train_bc import device_for

ROOT = Path(__file__).resolve().parents[2]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def summarize(prediction_rad, target_rad, reference_rad):
    p, y, q = (np.asarray(x, dtype=np.float64) for x in (prediction_rad, target_rad, reference_rad))
    require(p.shape == y.shape and p.ndim == 3 and p.shape[2] == 6 and q.shape == (len(p), 6) and len(p) > 0, '评价张量形状无效')
    require(all(np.isfinite(x).all() for x in (p, y, q)), '评价中有非有限值')
    errors = np.abs(p - y) * 180 / np.pi
    baseline = np.abs(q[:, None, :] - y) * 180 / np.pi
    model_mae, hold_mae = float(errors.mean()), float(baseline.mean())
    return {'windows': len(p), 'mae_deg': model_mae, 'hold_baseline_mae_deg': hold_mae,
            'improvement_vs_hold_percent': (1 - model_mae / hold_mae) * 100 if hold_mae > 1e-12 else None,
            'p50_absolute_error_deg': float(np.percentile(errors, 50)),
            'p95_absolute_error_deg': float(np.percentile(errors, 95)),
            'max_absolute_error_deg': float(errors.max()),
            'per_joint_mae_deg': errors.mean(axis=(0, 1)).tolist(),
            'per_joint_p95_deg': np.percentile(errors, 95, axis=(0, 1)).tolist(),
            'hold_per_joint_mae_deg': baseline.mean(axis=(0, 1)).tolist(),
            'per_horizon_mae_deg': errors.mean(axis=(0, 2)).tolist(),
            'hold_per_horizon_mae_deg': baseline.mean(axis=(0, 2)).tolist()}


def timing_diagnostics(samples):
    ages = np.array([(r['anchor_ns']-r['state_read_end_ns'])/1e6 for r in samples], dtype=float)
    groups = defaultdict(list)
    for row in samples:
        groups[(row['episode_id'], row['source_frame_index'])].append(row)
    differences, duplicated_groups = [], 0
    for rows in groups.values():
        if len(rows) < 2:
            continue
        duplicated_groups += 1
        for a, b in zip(rows, rows[1:]):
            # Identical source state + both source images, but shifted grid anchors.
            differences.append(np.abs(np.asarray(a['future_reference_rad'][0])-np.asarray(b['future_reference_rad'][0]))*180/np.pi)
    actual_source_anchors = all('anchor_index' in r for r in samples)
    return {'state_age_ms': {'min':float(ages.min()),'median':float(np.median(ages)),
                             'p95':float(np.percentile(ages,95)),'max':float(ages.max())},
            'repeated_source_frame_groups':duplicated_groups,
            'extra_grid_anchors_reusing_same_input':len(samples)-len(groups),
            'repeated_first_target_pair_mean_difference_deg':float(np.mean(differences)) if differences else 0,
            'repeated_first_target_pair_max_joint_difference_deg':float(np.max(differences)) if differences else 0,
            'input_state_age_is_a_model_feature':False,
            'note': ('Actual source-prepared anchors, not a fixed-rate input grid; camera arrivals are not exposure times'
                     if actual_source_anchors else
                     '20Hz anchors vs ~18.6Hz source can repeat identical inputs with different future labels; diagnostic, not proof of main error cause')}


@torch.no_grad()
def infer(model, dataset, indices, device, *, permute_images=False, batch_size=16):
    model.eval()
    predictions, targets, references, episode_ids = [], [], [], []
    variants = defaultdict(list)
    index_list = list(indices)
    permutation = np.roll(np.arange(len(dataset)), len(dataset) // 2)
    for start in range(0, len(index_list), batch_size):
        chosen = index_list[start:start + batch_size]
        rows = [dataset[i] for i in chosen]
        ws = torch.as_tensor(np.stack([r['observation.images.workspace'] for r in rows]), device=device)
        wrist = torch.as_tensor(np.stack([r['observation.images.wrist'] for r in rows]), device=device)
        state = torch.as_tensor(np.stack([r['observation.reference_state'] for r in rows]), device=device)
        normalized = model(ws, wrist, state).cpu().numpy()
        predictions.append(dataset.denormalize_action(normalized))
        targets.append(dataset.denormalize_action(np.stack([r['action'] for r in rows])))
        reference = state.cpu().numpy() * np.asarray(dataset.stats['state']['std']) + np.asarray(dataset.stats['state']['mean'])
        references.append(reference)
        episode_ids.extend(r['episode_id'] for r in rows)
        if permute_images:
            other = [dataset[int(permutation[i])] for i in chosen]
            shuffled_ws = torch.as_tensor(np.stack([r['observation.images.workspace'] for r in other]), device=device)
            shuffled_wrist = torch.as_tensor(np.stack([r['observation.images.wrist'] for r in other]), device=device)
            for name, a, b in (('shuffle_workspace', shuffled_ws, wrist),
                               ('shuffle_wrist', ws, shuffled_wrist),
                               ('shuffle_both_paired', shuffled_ws, shuffled_wrist)):
                output = model(a, b, state).cpu().numpy()
                variants[name].append(dataset.denormalize_action(output))
        if start and start % (batch_size * 32) == 0:
            print(f'validation analysis: {min(start + batch_size, len(index_list))}/{len(index_list)}', flush=True)
    return (np.concatenate(predictions), np.concatenate(targets), np.concatenate(references), episode_ids,
            {k: np.concatenate(v) for k, v in variants.items()})


def line_chart(path, series, *, title, xlabel, ylabel):
    """Dependency-free static SVG; values are measured, no smoothing or rescaling tricks."""
    w, h, left, right, top, bottom = 920, 340, 72, 30, 50, 55
    all_points = [point for _, points, _ in series for point in points]
    xmin, xmax = min(x for x, _ in all_points), max(x for x, _ in all_points)
    low, high = min(0, min(y for _, y in all_points)), max(0, max(y for _, y in all_points))
    span = max(high-low, 1e-9)
    ymin, ymax = (low-span*.05 if low < 0 else 0), high+span*.08
    xmax = xmax if xmax > xmin else xmin + 1
    ymax = ymax if ymax > 0 else 1
    xx = lambda x: left + (x-xmin)/(xmax-xmin)*(w-left-right)
    yy = lambda y: h-bottom-(y-ymin)/(ymax-ymin)*(h-top-bottom)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{html.escape(title)}</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#334155">',
             f'<text x="{left}" y="25" font-size="17">{html.escape(title)}</text>']
    for i in range(5):
        y = ymin+(ymax-ymin)*i/4
        parts.extend([f'<line x1="{left}" y1="{yy(y):.1f}" x2="{w-right}" y2="{yy(y):.1f}" stroke="#e2e8f0"/>',
                      f'<text x="{left-9}" y="{yy(y)+4:.1f}" text-anchor="end">{y:.3g}</text>'])
        x = xmin+(xmax-xmin)*i/4
        parts.append(f'<text x="{xx(x):.1f}" y="{h-bottom+22}" text-anchor="middle">{x:.3g}</text>')
    for i, (name, points, color) in enumerate(series):
        coords = ' '.join(f'{xx(x):.2f},{yy(y):.2f}' for x, y in points)
        parts.extend([f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>',
                      f'<text x="{left+i*270}" y="{h-5}" fill="{color}">{html.escape(name)}</text>'])
    parts.extend([f'<text x="{w/2}" y="{h-29}" text-anchor="middle">{html.escape(xlabel)}</text>',
                  f'<text transform="translate(17 {h/2}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>', '</g></svg>'])
    path.write_text(''.join(parts))


def analyze(run_path, output, device_name='auto', train_sample_count=2048):
    run_path, output = Path(run_path).resolve(), Path(output).resolve()
    require(not output.exists(), '分析目录已存在，禁止覆盖')
    result = json.loads((run_path/'result.json').read_text())
    require(result.get('mode') == 'train' and result.get('epochs') == 30 and not (run_path/'failed.json').exists(), '必须先完成30轮正式训练')
    history = json.loads((run_path/'history.json').read_text())
    require([r['epoch'] for r in history] == list(range(1, 31)), '30轮历史不完整')
    checkpoint_raw = (run_path/'best.pt').read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_raw).hexdigest()
    saved = torch.load(run_path/'best.pt', map_location='cpu', weights_only=True)
    require(saved.get('deployment_ready') is False and saved.get('smoke_only') is False, '检查点类型不符')
    best = min(history, key=lambda row: row['validation']['normalized_mse'])
    require(saved['epoch'] == best['epoch'], 'best.pt与验证选优历史不一致')
    config = json.loads((run_path/'run_config.json').read_text())
    dataset_path = Path(config['dataset'])
    digest = hashlib.sha256((dataset_path/'dataset.json').read_bytes()).hexdigest()
    require(saved['dataset_manifest_sha256'] == config['dataset_manifest_sha256'] == digest, '模型/数据来源不一致')
    validation = TeacherTrajectoryDataset(dataset_path, 'validation')
    train = TeacherTrajectoryDataset(dataset_path, 'train')
    require(saved['normalization'] == validation.stats == train.stats, '归一化不是同一冻结版本')
    require(train_sample_count > 0, '训练抽样数量必须为正')
    torch.set_num_threads(config['settings']['threads'])
    device = device_for(device_name)
    model = FutureChunkBC(saved['model_spec']['horizon']).to(device)
    model.load_state_dict(saved['model_state'], strict=True)
    p, y, q, episode_ids, variants = infer(model, validation, range(len(validation)), device, permute_images=True)
    metrics = summarize(p, y, q)
    require(abs(metrics['mae_deg']-best['validation']['mean_absolute_error_deg']) < 1e-3, '验证复算与训练记录不一致')
    indices = np.linspace(0, len(train)-1, min(train_sample_count, len(train)), dtype=int).tolist()
    tp, ty, tq, _, _ = infer(model, train, indices, device)
    train_metrics = summarize(tp, ty, tq)
    errors = np.abs(p-y)*180/np.pi
    episode_array = np.asarray(episode_ids)
    per_episode = {name: summarize(p[episode_array == name], y[episode_array == name], q[episode_array == name])
                   for name in sorted(set(episode_ids))}
    motion = np.max(np.abs(y-q[:, None, :])*180/np.pi, axis=(1,2)) > 5
    gripper_change = np.max(np.abs(y[:,:,5]-q[:,None,5])*180/np.pi, axis=1) > 5
    groups = {}
    for name, mask in (('future_excursion_gt_5deg', motion), ('future_excursion_le_5deg', ~motion),
                       ('gripper_future_excursion_gt_5deg', gripper_change)):
        groups[name] = summarize(p[mask], y[mask], q[mask]) if mask.any() else {'windows': 0}
    robot = saved['robot_snapshot']
    goals = p * 4096/(2*np.pi) + np.array([j['student_zero'] for j in robot['joints']])
    lower = np.array([j['student_range'][0] for j in robot['joints']])
    upper = np.array([j['student_range'][1] for j in robot['joints']])
    outside = (goals < lower) | (goals > upper)
    bounds = {'predicted_points_outside_fraction': float(outside.mean()),
              'windows_with_any_outside_fraction': float(outside.any(axis=(1,2)).mean()),
              'per_joint_points_outside_fraction': outside.mean(axis=(0,1)).tolist(),
              'id5_scope': 'current observed no-wrap branch only; not proof of independent winding safety',
              'outputs_were_clipped': False}
    timing = timing_diagnostics(validation.samples)
    ablations = {name: summarize(v, y, q) for name, v in variants.items()}
    worst_indices = np.argsort(errors.mean(axis=(1,2)))[-5:][::-1]
    worst = [{'episode_id': episode_ids[i], 'dataset_index': int(i),
              'anchor_index': validation.samples[i].get('anchor_index', validation.samples[i].get('grid_index')),
              'source_frame_index': validation.samples[i]['source_frame_index'],
              'time_s': validation.samples[i]['time_s'],
              'window_mae_deg': float(errors[i].mean()), 'per_joint_mae_deg': errors[i].mean(axis=0).tolist()}
             for i in worst_indices]
    report = {'run': str(run_path), 'epochs_completed': 30, 'selected_epoch': saved['epoch'],
              'checkpoint_sha256': checkpoint_hash, 'dataset_manifest_sha256': digest,
              'training_elapsed_s': result['elapsed_s'], 'analysis_device': str(device),
              'validation': metrics, 'fixed_checkpoint_train_sample': train_metrics,
              'train_eval_sample_count': len(indices),
              'validation_to_train_sample_mae_ratio': metrics['mae_deg']/max(train_metrics['mae_deg'],1e-12),
              'per_episode': per_episode, 'motion_groups': groups, 'image_permutations': ablations,
              'prediction_bounds': bounds, 'timing_diagnostics':timing, 'worst_validation_windows': worst,
              'final_epoch_validation': history[-1]['validation'],
              'test_split_evaluated': False, 'optimizer_steps_during_analysis': 0,
              'robot_hardware_accessed': False, 'deployment_ready': False,
              'limitations': ['预测误差不是学生跟随误差或抓取成功率；夹爪角度是编码器等效角，不是开口毫米',
                              '验证集仅10条同一天同场景演示，重叠窗口不等于独立试验，已用于选优，非最终无偏测试',
                              '图像置换造成视觉/状态不一致，只反映敏感性，不能证明目标识别或闭环因果能力',
                              '教师参考输入与学生反馈部署分布仍需单独验证；ID5实际跨零路径/绕线保护未部署验收']}
    output.mkdir(parents=True)
    write_json(output/'validation_analysis.json', report)
    line_chart(output/'training_curves.svg', [
        ('Train epoch-average (changing weights)', [(r['epoch'],r['train_normalized_mse']) for r in history], '#2563eb'),
        ('Validation end-of-epoch', [(r['epoch'],r['validation']['normalized_mse']) for r in history], '#db2777')],
        title='30 epochs: normalized prediction MSE', xlabel='Epoch', ylabel='Normalized MSE')
    horizon = validation.manifest['future_offsets_s']
    line_chart(output/'horizon_error.svg', [
        ('Frozen best checkpoint', list(zip(horizon, metrics['per_horizon_mae_deg'])), '#2563eb'),
        ('Hold current reference baseline', list(zip(horizon, metrics['hold_per_horizon_mae_deg'])), '#64748b')],
        title='Validation error by future offset', xlabel='Future offset (s)', ylabel='Mean absolute error (deg)')
    # Saved arrays make the summary independently reusable without loading test.
    np.savez_compressed(output/'validation_predictions.npz', predicted_rad=p, target_rad=y, reference_rad=q,
                        episode_ids=np.array(episode_ids), dataset_indices=np.arange(len(validation)))
    improvement = (f'{metrics["improvement_vs_hold_percent"]:.1f}%' if metrics['improvement_vs_hold_percent'] is not None
                   else '不可计算（保持基线误差为0）')
    text = ['# 30轮BC训练：验证集分析', '',
            f'- 实际训练耗时：{result["elapsed_s"]/60:.1f}分钟；按验证归一化MSE选择第 **{saved["epoch"]}** 轮。',
            f'- 使用验证集10条示教、{len(validation)}个窗口；留测集未评估；未连接机械臂。',
            f'- 验证未来参考位置MAE：**{metrics["mae_deg"]:.3f}°**；保持当前位置基线：**{metrics["hold_baseline_mae_deg"]:.3f}°**。',
            f'- 相比保持基线改善：{improvement}；标量绝对误差P95：{metrics["p95_absolute_error_deg"]:.3f}°。',
            f'- 同一最佳检查点训练抽样{len(indices)}窗口MAE：{train_metrics["mae_deg"]:.3f}°，验证/训练抽样比：{report["validation_to_train_sample_mae_ratio"]:.2f}。',
            '', '## 六轴误差（未来参考位置预测，不是硬件精度）', '', '| ID | 关节 | 模型MAE° | 保持基线MAE° | 模型P95° |', '|---|---|---:|---:|---:|']
    for i, joint in enumerate(robot['joints']):
        text.append(f'| {i+1} | {joint.get("name", "")} | {metrics["per_joint_mae_deg"][i]:.3f} | {metrics["hold_per_joint_mae_deg"][i]:.3f} | {metrics["per_joint_p95_deg"][i]:.3f} |')
    text += ['', '## 分组诊断', '', '| 分组定义 | 窗口数 | 模型MAE° | 保持基线MAE° |', '|---|---:|---:|---:|']
    for name, group in groups.items():
        if group['windows']:
            text.append(f'| {name} | {group["windows"]} | {group["mae_deg"]:.3f} | {group["hold_baseline_mae_deg"]:.3f} |')
    text += ['', '## 图像置换诊断（不用于重新选模型）', '', '| 输入 | MAE° | 相对正常图像变化° |', '|---|---:|---:|', f'| 正常双视角 | {metrics["mae_deg"]:.3f} | 0 |']
    for name, group in ablations.items():
        text.append(f'| {name} | {group["mae_deg"]:.3f} | {group["mae_deg"]-metrics["mae_deg"]:+.3f} |')
    text += ['', '## 边界与部署限制', '',
             f'未裁剪预测中，{bounds["predicted_points_outside_fraction"]*100:.3f}%的逐关节未来点超出当前学生软件范围；{bounds["windows_with_any_outside_fraction"]*100:.3f}%的窗口至少含一个超限点。',
             '不能把训练成功当作执行层安全认证；不会自动修改限位或将verified设为true。', '',
             '## 逐条验证演示', '', '| episode | 窗口 | 模型MAE° | 保持基线MAE° |', '|---|---:|---:|---:|']
    for name, group in per_episode.items():
        text.append(f'| {name} | {group["windows"]} | {group["mae_deg"]:.3f} | {group["hold_baseline_mae_deg"]:.3f} |')
    text += ['', '## 曲线', '', f'![训练与验证损失]({output / "training_curves.svg"})', '',
             f'![不同未来步的误差]({output / "horizon_error.svg"})', '',
             '训练曲线是一个epoch中不断更新模型时的平均损失，验证是epoch末固定模型，二者不能直接当作同一检查点的训练/验证差距；上面的固定检查点训练抽样更适合对照。',
             '', '## 解释边界', '', *['- '+value for value in report['limitations']], '',
             f'时间配对诊断：输入状态帧龄中位数{timing["state_age_ms"]["median"]:.1f}ms，P95 {timing["state_age_ms"]["p95"]:.1f}ms；{timing["extra_grid_anchors_reusing_same_input"]}个额外网格锚点复用相同源状态/图像，但未来标签时间向后移动。当前模型未输入状态帧龄。建议后续对照实际观测锚点/帧龄特征，不能直接认定这是全部误差的原因。', '',
             '详细数据见validation_analysis.json；预测数组见validation_predictions.npz。']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    require(hashlib.sha256((run_path/'best.pt').read_bytes()).hexdigest() == checkpoint_hash, '分析期间检查点改变')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto','cpu','mps','cuda'), default='auto')
    parser.add_argument('--train-eval-samples', type=int, default=2048)
    args = parser.parse_args()
    report = analyze(args.run, args.output or args.run/'validation_analysis', args.device, args.train_eval_samples)
    print(json.dumps({key:report[key] for key in ('selected_epoch','validation','fixed_checkpoint_train_sample','image_permutations','prediction_bounds')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
