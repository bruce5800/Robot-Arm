#!/usr/bin/env python3
"""Full offline ACT training on frozen V3 train/validation, never test/hardware.

Each epoch sees every training row once (including the last partial batch).
Validation is deterministic latent-zero inference without future labels as input.
Checkpoints are all retained, so best-selection does not overwrite another epoch.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import resource
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np

from lerobot_teacher_adapter import ExplicitFutureACTDataset, CAMERAS, ROOT, offline_cache
from prepare_teacher_dataset import digest, require
from test_act_local import prepare_batch, synchronize


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_settings(cfg):
    require(cfg.get('schema_version') == 1 and cfg.get('deployment_ready') is False, '正式离线训练配置/部署边界异常')
    require(cfg.get('device') == 'mps', '本机正式运行要求MPS，不静默回退CPU')
    for key, low, high in (('epochs', 1, 100), ('batch_size', 1, 16), ('threads', 1, 12), ('preflight_steps', 2, 10)):
        require(type(cfg.get(key)) is int and low <= cfg[key] <= high, f'{key}无效')
    for key in ('learning_rate', 'weight_decay', 'gradient_clip_norm'):
        require(type(cfg.get(key)) in (int, float) and math.isfinite(cfg[key]) and cfg[key] > 0, f'{key}无效')
    require(cfg['learning_rate'] <= 1e-3 and cfg['num_workers'] == 0, '学习率或单进程加载配置异常')
    require(cfg['selection_metric'] == 'validation_normalized_l1', '不得中途改验证选优指标')
    require(cfg['initialization'] == 'imagenet_backbone_new_act_not_smoke_checkpoint', '不允许续用小样本烟雾测试权重')


def epoch_indices(length, seed, epoch):
    require(length > 0 and epoch > 0, '训练长度/轮次无效')
    return np.random.default_rng(seed + epoch).permutation(length)


def batches(dataset, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield [dataset[int(i)] for i in indices[start:start + batch_size]]


def seed_everything(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build_policy(cfg, dataset, shape):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    config = ACTConfig(device=cfg['device'], chunk_size=dataset.manifest['horizon_steps'], n_action_steps=1,
        input_features={'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                        **{f'observation.images.{c}': PolicyFeature(type=FeatureType.VISUAL, shape=shape) for c in CAMERAS}},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        optimizer_lr=cfg['learning_rate'], optimizer_lr_backbone=cfg['learning_rate'])
    return ACTPolicy(config).to(cfg['device'])


def make_optimizer(policy, cfg):
    import torch
    return torch.optim.AdamW(policy.get_optim_params(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])


def train_step(policy, optimizer, rows, stats, cfg):
    import torch
    batch = prepare_batch(rows, stats, cfg['device'], targets=True)
    policy.train(); optimizer.zero_grad(set_to_none=True)
    loss, details = policy(batch)
    require(bool(torch.isfinite(loss)), 'ACT loss非有限，停止')
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg['gradient_clip_norm'])
    require(bool(torch.isfinite(grad)), 'ACT梯度非有限，停止')
    optimizer.step()
    return {'loss': float(loss.detach().cpu()), **{k: float(v) for k, v in details.items()},
            'gradient_norm_before_clip': float(grad.detach().cpu())}


def prediction_metrics(prediction, target, current, stats, robot):
    """Prediction/target normalized; current is raw reference rad, NOT feedback."""
    p, y, q = map(lambda x: np.asarray(x, dtype=np.float64), (prediction, target, current))
    require(p.shape == y.shape and p.ndim == 3 and p.shape[2] == 6 and q.shape == (len(p), 6), '评价维度无效')
    require(len(p) > 0 and all(np.isfinite(x).all() for x in (p, y, q)), '评价数据无效')
    scale = np.asarray(stats['action']['std'])
    mean = np.asarray(stats['action']['mean'])
    rad, actual = p * scale + mean, y * scale + mean
    error = np.abs(rad - actual) * 180 / np.pi
    hold = np.abs(q[:, None, :] - actual) * 180 / np.pi
    low = np.max(np.abs(actual - q[:, None, :]) * 180 / np.pi, axis=(1, 2)) <= 5
    goals = rad * 4096 / (2 * np.pi) + np.array([j['student_zero'] for j in robot['joints']])
    lower = np.array([j['student_range'][0] for j in robot['joints']])
    upper = np.array([j['student_range'][1] for j in robot['joints']])
    outside = (goals < lower) | (goals > upper)
    return {'windows': len(p), 'normalized_l1': float(np.abs(p-y).mean()), 'normalized_mse': float(((p-y)**2).mean()),
            'mae_deg': float(error.mean()), 'first_step_mae_deg': float(error[:, 0].mean()),
            'last_step_mae_deg': float(error[:, -1].mean()), 'p95_absolute_error_deg': float(np.percentile(error, 95)),
            'per_joint_mae_deg': error.mean(axis=(0, 1)).tolist(), 'per_horizon_mae_deg': error.mean(axis=(0, 2)).tolist(),
            'hold_mae_deg': float(hold.mean()), 'hold_first_step_mae_deg': float(hold[:, 0].mean()),
            'hold_per_horizon_mae_deg': hold.mean(axis=(0, 2)).tolist(),
            'low_motion_windows': int(low.sum()), 'low_motion_mae_deg': float(error[low].mean()) if low.any() else None,
            'low_motion_hold_mae_deg': float(hold[low].mean()) if low.any() else None,
            'outside_points_fraction': float(outside.mean()), 'windows_with_outside_fraction': float(outside.any(axis=(1, 2)).mean()),
            'outputs_clipped': False}


def evaluate(policy, dataset, stats, robot, cfg):
    import torch
    require(dataset.split == 'validation', '正式选优只允许完整validation，不加载留测')
    predictions, targets, current = [], [], []
    policy.eval()
    with torch.no_grad():
        for rows in batches(dataset, np.arange(len(dataset)), cfg['batch_size']):
            # The target is used only for scoring AFTER prediction, never inference input.
            obs = prepare_batch(rows, stats, cfg['device'], targets=False)
            predicted = policy.predict_action_chunk(obs).cpu().numpy()
            actual = np.stack([r['action'].numpy() for r in rows])
            normalized_target = (actual - np.asarray(stats['action']['mean'])) / np.asarray(stats['action']['std'])
            predictions.append(predicted); targets.append(normalized_target)
            current.append(np.stack([r['observation.state'].numpy() for r in rows]))
    p, y, q = map(np.concatenate, (predictions, targets, current))
    require(len(p) == len(dataset), '验证集没有全量遍历')
    return prediction_metrics(p, y, q, stats, robot), (p, y, q)


def checkpoint(policy, output, epoch, step, metrics, stats, robot, manifest_sha):
    path = output / 'checkpoints' / f'epoch_{epoch:03d}'
    require(not path.exists(), '不能覆盖已经保存的轮次检查点')
    policy.save_pretrained(path)
    atomic_json(path / 'LOCAL_OFFLINE_ONLY.json', {
        'epoch': epoch, 'global_step': step, 'metrics': metrics, 'smoke_only': False, 'deployment_ready': False,
        'normalization': stats, 'robot_snapshot': robot, 'adaptation_sha256': manifest_sha,
        'selection_metric': 'validation_normalized_l1',
        'action_delivery': 'derived_teacher_future_reference_NOT_sent_commands',
        'checkpoint_sha256': digest(path / 'model.safetensors')})
    return str(path.relative_to(output))


def run(cfg, dataset_path, output):
    validate_settings(cfg); offline_cache()
    import torch
    import draccus
    require(torch.backends.mps.is_available(), '当前进程不能访问MPS，拒绝静默回退CPU')
    torch.set_num_threads(cfg['threads'])
    dataset_path, output = Path(dataset_path).resolve(), Path(output).resolve()
    require(not output.exists(), '正式训练输出已存在，禁止覆盖')
    require(shutil.disk_usage(output.parent).free > 10 * 1024**3, '至少需要10GiB空闲空间存放30轮检查点')
    backbone = ROOT / '.cache-act/torch/hub/checkpoints/resnet18-f37072fd.pth'
    require(backbone.is_file() and digest(backbone).startswith('f37072fd'), '缺少有效的官方ResNet18缓存')
    train = ExplicitFutureACTDataset(dataset_path, 'train')
    validation = ExplicitFutureACTDataset(dataset_path, 'validation', verify=False)
    stats = train.stats
    robot = json.loads((dataset_path / 'source_robot_snapshot.json').read_text())
    shape = tuple(train[0]['observation.images.workspace'].shape)
    manifest_sha = digest(dataset_path / 'adaptation.json')
    output.mkdir(parents=True)
    for name in ('train_act.py', 'test_act_local.py', 'lerobot_teacher_adapter.py'):
        dst = output / 'provenance' / name; dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(name), dst)
    shutil.copyfile(ROOT / 'requirements-act-lock.txt', output / 'provenance/requirements-act-lock.txt')
    history, global_step = [], 0
    start = time.monotonic()
    def progress(status, **extra):
        atomic_json(output / 'progress.json', {'status': status, 'updated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'global_step': global_step, 'epochs_completed': len(history), 'elapsed_s': time.monotonic()-start,
            'hardware_accessed': False, 'test_split_used': False, 'deployment_ready': False, **extra})
    try:
        progress('preflight', requested_batch_size=cfg['batch_size'])
        # Discard all preflight weights; restart RNG/model/optimizer before epoch 1.
        attempts = []
        for size in dict.fromkeys((cfg['batch_size'], min(4, cfg['batch_size']))):
            seed_everything(cfg['seed'])
            probe = build_policy(cfg, train, shape); opt = make_optimizer(probe, cfg)
            rows = [train[i] for i in range(min(size, len(train)))]
            times = []
            try:
                for _ in range(cfg['preflight_steps']):
                    synchronize(cfg['device']); tick = time.perf_counter()
                    train_step(probe, opt, rows, stats, cfg); synchronize(cfg['device'])
                    times.append(time.perf_counter()-tick)
                attempts.append({'batch_size': size, 'passed': True, 'step_s': times,
                                 'mps_driver_allocated_gib': torch.mps.driver_allocated_memory()/1024**3})
                cfg = dict(cfg, batch_size=size)
                break
            except RuntimeError as exc:
                attempts.append({'batch_size': size, 'passed': False, 'error': str(exc)})
                if 'out of memory' not in str(exc).lower() or size <= 4:
                    raise
            finally:
                del probe, opt
                torch.mps.empty_cache()
        else:
            raise ValueError('所有batch兼容性检查失败')
        atomic_json(output / 'preflight.json', {'attempts': attempts, 'weights_discarded': True})
        seed_everything(cfg['seed'])
        policy = build_policy(cfg, train, shape); optimizer = make_optimizer(policy, cfg)
        config = {'settings': cfg, 'policy': draccus.encode(policy.config), 'dataset': str(dataset_path),
                  'adaptation_sha256': manifest_sha, 'source_dataset_sha256': train.manifest['source_dataset_sha256'],
                  'normalization': stats, 'robot_snapshot': robot, 'train_windows': len(train), 'validation_windows': len(validation),
                  'parameter_count': sum(p.numel() for p in policy.parameters()), 'platform': platform.platform(),
                  'packages': {p: importlib.metadata.version(p) for p in ('lerobot', 'torch', 'torchvision', 'numpy', 'datasets')},
                  'test_split_used': False, 'hardware_accessed': False, 'deployment_ready': False,
                  'preflight_weights_used_for_training': False, 'smoke_weights_used': False,
                  'all_rows_per_epoch': True, 'drop_last': False, 'num_workers': 0,
                  'selection_metric': 'validation_normalized_l1', 'checkpoint_retention': 'every_epoch',
                  'formal_training_started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
        atomic_json(output / 'run_config.json', config)
        best = None
        print(f'ACT full training: {len(train)} train / {len(validation)} val; batch={cfg["batch_size"]}; epochs={cfg["epochs"]}', flush=True)
        formal_start = time.monotonic()
        for epoch in range(1, cfg['epochs']+1):
            epoch_start = time.monotonic(); totals = {}; seen = 0; data_seconds = 0.0; compute_seconds = 0.0
            indices = epoch_indices(len(train), cfg['seed'], epoch)
            iterator = iter(batches(train, indices, cfg['batch_size']))
            for batch_index in range(math.ceil(len(train)/cfg['batch_size'])):
                tick = time.perf_counter(); rows = next(iterator); data_seconds += time.perf_counter()-tick
                synchronize(cfg['device']); tick = time.perf_counter()
                values = train_step(policy, optimizer, rows, stats, cfg)
                synchronize(cfg['device']); compute_seconds += time.perf_counter()-tick
                for key, value in values.items(): totals[key] = totals.get(key, 0.0) + value * len(rows)
                seen += len(rows); global_step += 1
                if batch_index == 0 or global_step % 100 == 0:
                    progress('training', current_epoch=epoch, epoch_training_rows=seen, epoch_total_rows=len(train),
                             batch_size=cfg['batch_size'], latest_loss=values['loss'], best=best)
                if global_step % 250 == 0:
                    print(f'epoch {epoch}/{cfg["epochs"]} rows {seen}/{len(train)} step {global_step} loss {values["loss"]:.5f}', flush=True)
            require(seen == len(train), '未遍历所有训练窗口')
            progress('validating', current_epoch=epoch, best=best)
            val_start = time.monotonic()
            metrics, arrays = evaluate(policy, validation, stats, robot, cfg)
            val_seconds = time.monotonic()-val_start
            path = checkpoint(policy, output, epoch, global_step, metrics, stats, robot, manifest_sha)
            improved = best is None or metrics['normalized_l1'] < best['normalized_l1']
            if improved:
                best = {'epoch': epoch, 'checkpoint': path, 'normalized_l1': metrics['normalized_l1'],
                        'validation': metrics}
                np.savez_compressed(output / 'best_validation_predictions.npz', predicted_normalized=arrays[0],
                                    target_normalized=arrays[1], current_reference_rad=arrays[2])
                atomic_json(output / 'best.json', best)
            row = {'epoch': epoch, 'global_step': global_step, 'train_windows_seen': seen,
                   'train_epoch_average': {k: v/seen for k, v in totals.items()}, 'validation': metrics,
                   'data_loading_s': data_seconds, 'train_compute_s': compute_seconds, 'validation_s': val_seconds,
                   'epoch_elapsed_s': time.monotonic()-epoch_start, 'checkpoint': path,
                   'mps_driver_allocated_gib': torch.mps.driver_allocated_memory()/1024**3,
                   'process_peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**3}
            history.append(row); atomic_json(output / 'history.json', history)
            eta = (time.monotonic()-formal_start) / epoch * (cfg['epochs']-epoch)
            progress('epoch_completed', best=best, estimated_remaining_s=eta)
            print(f'EPOCH {epoch}: val_l1={metrics["normalized_l1"]:.6f} MAE={metrics["mae_deg"]:.3f} first={metrics["first_step_mae_deg"]:.3f} hold={metrics["hold_mae_deg"]:.3f}; best={best["epoch"]}; seconds={row["epoch_elapsed_s"]:.1f}; ETA={eta/60:.1f}min', flush=True)
            require(digest(dataset_path / 'adaptation.json') == manifest_sha, '训练期间数据集清单改变')
        result = {'completed': True, 'epochs_completed': len(history), 'global_steps': global_step,
                  'elapsed_s': time.monotonic()-start, 'best': best, 'final_validation': history[-1]['validation'],
                  'test_split_used': False, 'hardware_accessed': False, 'deployment_ready': False,
                  'smoke_only': False, 'note': '完整离线训练，不代表闭环抓取成功或ID5执行验收'}
        atomic_json(output / 'result.json', result); progress('complete', best=best)
        return result
    except BaseException as exc:
        progress('interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        atomic_json(output / 'failed.json', {'error': repr(exc), 'global_step': global_step,
                                           'epochs_completed': len(history), 'deployment_ready': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/act_training_v1.json')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/teacher_lerobot_v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text()), args.dataset, args.output), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
